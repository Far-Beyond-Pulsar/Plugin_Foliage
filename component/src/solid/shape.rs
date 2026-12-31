//! What of a plant's mesh is solid, as a few hundred triangles at most.
//!
//! The mesh is cut by level planes. Where a plane goes through something thick,
//! a trunk or a rock, the cut is a closed outline; a leaf card gives an open
//! line or an outline without width, and is left out. The outlines of one
//! thing are followed from plane to plane, starting near the ground, and joined
//! to a closed tube: a trunk and the forks that go on from it, or all of a rock.
//!
//! So a tree stops who walks into its trunk and not who walks under its leaves,
//! and nobody has to say which mesh is a tree.

use std::collections::HashMap;
use std::f32::consts::{PI, TAU};

use glam::{Vec2, Vec3};

/// Metres of the thinnest thing that is solid: grass, twigs and the stalks of
/// flowers are not.
const THINNEST: f32 = 0.08;
/// Metres of the lowest plant that is solid: pebbles are not.
const LOWEST: f32 = 0.2;
/// Metres between two planes, and the least and most of them.
const APART: f32 = 0.6;
const PLANES: (f32, f32) = (8.0, 20.0);
/// How far into the mesh's height the first and the last plane are. No round
/// number: a plane through a row of vertices cuts nothing cleanly.
const INSET: f32 = 0.030_103;
/// Metres that corners of one place may be apart.
const SEAM: f32 = 0.000_2;
/// Sides of a tube, and of one wider than [`WIDE`] metres.
const SIDES: usize = 8;
const MORE_SIDES: usize = 12;
const WIDE: f32 = 1.0;
/// The most tubes of a plant, the widest ones.
const MOST_TUBES: usize = 8;
/// How much of what an outline goes round has to be inside it. A curled leaf
/// with two sides goes round much and has little inside.
const FILLED: f32 = 0.2;
/// How far a tube may be off the outlines it is made of: a share of its width,
/// and the most metres.
const OFF: (f32, f32) = (0.05, 0.05);

/// A closed tube of the shape: which of its vertices and triangles are its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Tube {
    pub vertices: std::ops::Range<usize>,
    pub triangles: std::ops::Range<usize>,
}

/// The solid part of a plant, in its mesh's space. Triangles face outwards.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlantShape {
    pub vertices: Vec<Vec3>,
    pub triangles: Vec<[u32; 3]>,
    pub tubes: Vec<Tube>,
    /// How far a vertex is from the plant's base at most.
    pub reach: f32,
}

/// A closed cut through the mesh.
struct Outline {
    middle: Vec2,
    /// As wide as a circle of its area.
    width: f32,
    segments: Vec<[Vec2; 2]>,
}

/// The outlines of one thing, from plane to plane.
struct Track {
    first: usize,
    outlines: Vec<Outline>,
}

impl PlantShape {
    /// What is solid of a mesh. `None` when nothing of it is.
    pub fn of(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> Option<Self> {
        let (points, triangles) = weld(vertices, triangles);
        let heights = triangles.iter().flatten().map(|&i| points[i as usize].y);
        let (low, high) = heights.fold((f32::MAX, f32::MIN), |(low, high), y| {
            (low.min(y), high.max(y))
        });
        let height = high - low;
        if !(height.is_finite() && height >= LOWEST) {
            return None;
        }
        let count = (height / APART).ceil().clamp(PLANES.0, PLANES.1) as usize;
        let planes: Vec<f32> = (0..count)
            .map(|i| i as f32 / (count - 1) as f32)
            .map(|share| low + height * (INSET + share * (1.0 - 2.0 * INSET)))
            .collect();
        let mut cuts: Vec<Vec<[(Edge, Vec2); 2]>> = vec![Vec::new(); count];
        for triangle in &triangles {
            cut(&points, triangle, &planes, &mut cuts);
        }
        let tracks = follow(cuts.into_iter().map(outlines).collect());
        let mut shape = Self::default();
        for track in &tracks {
            shape.add(track, &planes, (low, high));
        }
        shape.reach = shape
            .vertices
            .iter()
            .map(|v| v.length())
            .fold(0.0, f32::max);
        (!shape.triangles.is_empty()).then_some(shape)
    }

    /// Adds the tube round `track`.
    fn add(&mut self, track: &Track, planes: &[f32], (low, high): (f32, f32)) {
        let widest = track.outlines.iter().map(|o| o.width).fold(0.0, f32::max);
        let sides = if widest > WIDE { MORE_SIDES } else { SIDES };
        let mut rings: Vec<Vec<Vec3>> = track
            .outlines
            .iter()
            .enumerate()
            .map(|(i, outline)| outline.ring(planes[track.first + i], sides))
            .collect();
        // On to the ends of the mesh, or half way to where it is no more. A
        // fork begins inside of what it comes from.
        let last = track.first + track.outlines.len() - 1;
        let start = match track.first {
            0 => low,
            first => planes[first - 1],
        };
        let end = planes
            .get(last + 1)
            .map_or(high, |next| (planes[last] + next) * 0.5);
        let level = |ring: &[Vec3], y: f32| ring.iter().map(|v| v.with_y(y)).collect::<Vec<_>>();
        if last == track.first {
            rings = vec![level(&rings[0], start), level(&rings[0], end)];
        } else {
            // The way it leans at that end.
            let ends = [(0, 1, start), (rings.len() - 1, rings.len() - 2, end)];
            for (at, inner, y) in ends {
                let from = track.outlines[inner].middle - track.outlines[at].middle;
                let share = (y - rings[at][0].y) / (rings[inner][0].y - rings[at][0].y);
                for vertex in &mut rings[at] {
                    *vertex = Vec3::new(vertex.x + from.x * share, y, vertex.z + from.y * share);
                }
            }
        }
        let rings = thinned(rings, (OFF.0 * widest).min(OFF.1));

        let (vertices, triangles) = (self.vertices.len(), self.triangles.len());
        let sides = sides as u32;
        let corner = |ring: usize, side: u32| vertices as u32 + ring as u32 * sides + side % sides;
        for ring in 1..rings.len() {
            for side in 0..sides {
                let below = [corner(ring - 1, side), corner(ring - 1, side + 1)];
                let above = [corner(ring, side), corner(ring, side + 1)];
                self.triangles.push([below[0], above[0], below[1]]);
                self.triangles.push([below[1], above[0], above[1]]);
            }
        }
        let top = rings.len() - 1;
        for side in 1..sides - 1 {
            self.triangles
                .push([corner(0, 0), corner(0, side), corner(0, side + 1)]);
            self.triangles
                .push([corner(top, 0), corner(top, side + 1), corner(top, side)]);
        }
        self.vertices.extend(rings.into_iter().flatten());
        self.tubes.push(Tube {
            vertices: vertices..self.vertices.len(),
            triangles: triangles..self.triangles.len(),
        });
    }
}

/// The mesh with one vertex for each place: seams of its textures do not part
/// it, nor does a corner that was worked out twice and rounded apart.
fn weld(vertices: &[[f32; 3]], triangles: &[[u32; 3]]) -> (Vec<Vec3>, Vec<[u32; 3]>) {
    let mut known: HashMap<[u32; 3], u32> = HashMap::with_capacity(vertices.len());
    // By the cube of twice the width of a seam that each is in.
    let mut cubes: HashMap<[i32; 3], Vec<u32>> = HashMap::new();
    let mut points: Vec<Vec3> = Vec::new();
    let mut place = |at: Vec3| {
        // The cubes that what is as near as a seam may be in.
        let ends = [at - SEAM, at + SEAM].map(|at| (at / (2.0 * SEAM)).floor().as_ivec3());
        let span = |axis: usize| ends[0][axis]..=ends[1][axis];
        let near = span(0)
            .flat_map(|x| span(1).flat_map(move |y| span(2).map(move |z| [x, y, z])))
            .filter_map(|cube| cubes.get(&cube))
            .flatten()
            .find(|&&other| points[other as usize].distance(at) <= SEAM);
        if let Some(&near) = near {
            return near;
        }
        let index = points.len() as u32;
        points.push(at);
        let own = (at / (2.0 * SEAM)).floor().as_ivec3().to_array();
        cubes.entry(own).or_default().push(index);
        index
    };
    let of: Vec<u32> = vertices
        .iter()
        .map(|vertex| {
            let key = vertex.map(f32::to_bits);
            *known
                .entry(key)
                .or_insert_with(|| place(Vec3::from_array(*vertex)))
        })
        .collect();
    let triangles = triangles
        .iter()
        .filter_map(|triangle| {
            let mut corners = [0; 3];
            for (corner, &index) in corners.iter_mut().zip(triangle) {
                *corner = *of.get(index as usize)?;
            }
            let [a, b, c] = corners;
            let is_whole = corners.iter().all(|&i| points[i as usize].is_finite());
            (is_whole && a != b && b != c && c != a).then_some(corners)
        })
        .collect();
    (points, triangles)
}

/// The edge of the mesh that a plane goes through, by its two vertices.
type Edge = (u32, u32);

/// Adds the line in which each plane cuts `triangle`.
fn cut(points: &[Vec3], triangle: &[u32; 3], planes: &[f32], cuts: &mut [Vec<[(Edge, Vec2); 2]>]) {
    let heights = triangle.map(|i| points[i as usize].y);
    let [low, high] = [f32::min, f32::max].map(|pick| heights.into_iter().reduce(pick));
    let (Some(low), Some(high)) = (low, high) else {
        return;
    };
    let first = planes.partition_point(|&y| y < low);
    for (plane, cuts) in planes.iter().zip(cuts).skip(first) {
        if *plane > high {
            return;
        }
        let mut ends = (0..3).filter_map(|i| {
            let (a, b) = (triangle[i], triangle[(i + 1) % 3]);
            // The same way round for both triangles of an edge.
            let (a, b) = (a.min(b), a.max(b));
            let (from, to) = (points[a as usize], points[b as usize]);
            ((from.y < *plane) != (to.y < *plane)).then(|| {
                let at = from.lerp(to, (plane - from.y) / (to.y - from.y));
                ((a, b), Vec2::new(at.x, at.z))
            })
        });
        if let (Some(from), Some(to)) = (ends.next(), ends.next()) {
            cuts.push([from, to]);
        }
    }
}

/// The closed outlines among the lines of one plane that go round something.
fn outlines(lines: Vec<[(Edge, Vec2); 2]>) -> Vec<Outline> {
    let mut at: HashMap<Edge, Vec<u32>> = HashMap::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        for (edge, _) in line {
            at.entry(*edge).or_default().push(i as u32);
        }
    }
    let mut used = vec![false; lines.len()];
    let mut found = Vec::new();
    for first in 0..lines.len() {
        if std::mem::replace(&mut used[first], true) {
            continue;
        }
        let [(start, from), (mut end, to)] = lines[first];
        let mut segments = vec![[from, to]];
        while end != start {
            let next = at[&end].iter().find(|&&next| !used[next as usize]);
            let Some(&next) = next else {
                break;
            };
            used[next as usize] = true;
            let [a, b] = lines[next as usize];
            let (from, on) = if a.0 == end { (a, b) } else { (b, a) };
            segments.push([from.1, on.1]);
            end = on.0;
        }
        if end == start {
            found.extend(Outline::of(segments));
        }
    }
    found
}

impl Outline {
    fn of(segments: Vec<[Vec2; 2]>) -> Option<Self> {
        let length: f32 = segments.iter().map(|[a, b]| a.distance(*b)).sum();
        if length <= 0.0 {
            return None;
        }
        let weighed = |[a, b]: &[Vec2; 2]| (*a + *b) * 0.5 * a.distance(*b);
        let middle = segments.iter().map(weighed).sum::<Vec2>() / length;
        let part = |[a, b]: &[Vec2; 2]| (*a - middle).perp_dot(*b - middle) * 0.5;
        let area = segments.iter().map(part).sum::<f32>().abs();
        let outline = Self {
            middle,
            width: 2.0 * (area / PI).sqrt(),
            segments,
        };
        // What it goes round, of which its own area is a part.
        let radii = outline.radii(SIDES);
        let around = 0.5 * (TAU / SIDES as f32).sin();
        let around: f32 = (0..SIDES)
            .map(|i| radii[i] * radii[(i + 1) % SIDES] * around)
            .sum();
        (outline.width >= THINNEST && area >= around * FILLED).then_some(outline)
    }

    /// How far it is from its middle, `sides` ways round.
    fn radii(&self, sides: usize) -> Vec<f32> {
        let mut radii = vec![0.0_f32; sides];
        for (side, radius) in radii.iter_mut().enumerate() {
            let way = Vec2::from_angle(side as f32 / sides as f32 * TAU);
            for &[a, b] in &self.segments {
                let (a, b) = (a - self.middle, b - self.middle);
                let (left, right) = (way.perp_dot(a), way.perp_dot(b));
                if (left < 0.0) == (right < 0.0) {
                    continue;
                }
                let along = a.lerp(b, left / (left - right)).dot(way);
                *radius = radius.max(along);
            }
        }
        // Where the middle is outside of a bent one.
        let least = self.width * 0.1;
        for radius in &mut radii {
            *radius = radius.max(least);
        }
        radii
    }

    fn ring(&self, y: f32, sides: usize) -> Vec<Vec3> {
        let radii = self.radii(sides).into_iter().enumerate();
        radii
            .map(|(side, radius)| {
                let way = Vec2::from_angle(side as f32 / sides as f32 * TAU);
                let at = self.middle + way * radius;
                Vec3::new(at.x, y, at.y)
            })
            .collect()
    }

    /// How far the middle of `next`, on the next plane, is from this one's, if
    /// it goes on from here.
    fn goes_on_as(&self, next: &Self) -> Option<f32> {
        let far = self.middle.distance(next.middle);
        (far < (self.width + next.width) * 0.5).then_some(far)
    }
}

/// The things that begin on the lowest two planes that meet any, and what forks
/// off them.
fn follow(planes: Vec<Vec<Outline>>) -> Vec<Track> {
    let mut done: Vec<Track> = Vec::new();
    let mut open: Vec<Track> = Vec::new();
    let mut met = 0;
    for (plane, outlines) in planes.into_iter().enumerate() {
        met += usize::from(!outlines.is_empty());
        let is_start = met <= 2;
        let mut next: Vec<Option<Outline>> = outlines.into_iter().map(Some).collect();
        // The nearest pairs first, so that a trunk goes on as itself.
        let mut pairs: Vec<(f32, usize, usize)> = Vec::new();
        for (from, track) in open.iter().enumerate() {
            let last = track.outlines.last();
            for (to, outline) in next.iter().enumerate() {
                let far = last
                    .zip(outline.as_ref())
                    .and_then(|(a, b)| a.goes_on_as(b));
                pairs.extend(far.map(|far| (far, from, to)));
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut goes_on = vec![false; open.len()];
        let mut forks = Vec::new();
        for (_, from, to) in pairs {
            if !goes_on[from] {
                if let Some(outline) = next[to].take() {
                    goes_on[from] = true;
                    open[from].outlines.push(outline);
                }
            } else {
                forks.push(to);
            }
        }
        for (track, goes_on) in std::mem::take(&mut open).into_iter().zip(goes_on) {
            if goes_on {
                open.push(track);
            } else {
                done.push(track);
            }
        }
        let is_fork = |to: &usize| is_start || forks.contains(to);
        let new = (0..next.len()).filter(is_fork).collect::<Vec<_>>();
        open.extend(new.into_iter().filter_map(|to| {
            Some(Track {
                first: plane,
                outlines: vec![next[to].take()?],
            })
        }));
    }
    done.append(&mut open);
    let widest = |track: &Track| track.outlines.iter().map(|o| o.width).fold(0.0, f32::max);
    done.sort_by(|a, b| widest(b).total_cmp(&widest(a)));
    done.truncate(MOST_TUBES);
    done
}

/// Without the rings that are where the ones around them have them anyway.
fn thinned(rings: Vec<Vec<Vec3>>, off: f32) -> Vec<Vec<Vec3>> {
    let fits = |from: usize, to: usize| {
        (from + 1..to).all(|between| {
            let (a, b) = (&rings[from], &rings[to]);
            let share = (rings[between][0].y - a[0].y) / (b[0].y - a[0].y);
            let mut corners = a.iter().zip(b).zip(&rings[between]);
            corners.all(|((a, b), is)| a.lerp(*b, share).distance(*is) <= off)
        })
    };
    let mut kept = vec![0];
    let mut at = 0;
    while at + 1 < rings.len() {
        let next = (at + 1..rings.len()).rev().find(|&to| fits(at, to));
        at = next.unwrap_or(at + 1);
        kept.push(at);
    }
    kept.into_iter().map(|ring| rings[ring].clone()).collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    #[derive(Default)]
    pub(crate) struct Mesh {
        pub vertices: Vec<[f32; 3]>,
        pub triangles: Vec<[u32; 3]>,
    }

    impl Mesh {
        /// A closed round thing whose rings are at `(height, radius, x)`.
        pub fn round(mut self, rings: &[(f32, f32, f32)]) -> Self {
            const SIDES: u32 = 16;
            let first = self.vertices.len() as u32;
            for &(y, radius, x) in rings {
                for side in 0..SIDES {
                    let way = Vec2::from_angle(side as f32 / SIDES as f32 * TAU) * radius;
                    self.vertices.push([x + way.x, y, way.y]);
                }
            }
            for ring in 0..rings.len() as u32 - 1 {
                for side in 0..SIDES {
                    let corner = |ring, side| first + ring * SIDES + side % SIDES;
                    let (a, b) = (corner(ring, side), corner(ring, side + 1));
                    let (c, d) = (corner(ring + 1, side), corner(ring + 1, side + 1));
                    self.triangles.extend([[a, c, b], [b, c, d]]);
                }
            }
            self
        }

        /// `count` upright leaf cards of a metre, `from` metres up.
        pub fn leaves(mut self, count: u32, from: f32) -> Self {
            for i in 0..count {
                let way = Vec2::from_angle(i as f32 * 2.4) * (0.3 + i as f32 / count as f32 * 2.0);
                let y = from + (i % 7) as f32 * 0.3;
                let first = self.vertices.len() as u32;
                for (across, up) in [(-0.5, 0.0), (0.5, 0.0), (0.5, 1.0), (-0.5, 1.0)] {
                    self.vertices.push([way.x + across, y + up, way.y]);
                }
                // Both sides, as some exporters write them.
                for [a, b, c] in [[0, 1, 2], [0, 2, 3], [0, 2, 1], [0, 3, 2]] {
                    self.triangles.push([first + a, first + b, first + c]);
                }
            }
            self
        }

        pub fn shape(&self) -> Option<PlantShape> {
            PlantShape::of(&self.vertices, &self.triangles)
        }

        pub fn tree() -> Self {
            Self::default()
                .round(&[(-0.2, 0.3, 0.0), (4.0, 0.25, 0.0), (8.0, 0.1, 0.0)])
                .leaves(200, 3.0)
        }
    }

    fn bounds(shape: &PlantShape) -> (Vec3, Vec3) {
        let ends = (Vec3::MAX, Vec3::MIN);
        shape
            .vertices
            .iter()
            .fold(ends, |(low, high), v| (low.min(*v), high.max(*v)))
    }

    /// The volume its triangles go round; positive when they face outwards.
    fn volume(shape: &PlantShape) -> f32 {
        let corner = |i: u32| shape.vertices[i as usize];
        let part = |&[a, b, c]: &[u32; 3]| corner(a).dot(corner(b).cross(corner(c))) / 6.0;
        shape.triangles.iter().map(part).sum()
    }

    #[test]
    fn a_trees_trunk_is_solid_and_its_leaves_are_not() {
        let shape = Mesh::tree().shape().expect("a trunk");
        let (low, high) = bounds(&shape);
        assert_eq!(shape.tubes.len(), 1);
        assert!(
            high.x < 0.32 && low.x > -0.32,
            "no wider than the trunk: {high}"
        );
        assert!((low.y + 0.2).abs() < 0.01 && high.y > 7.0, "{low} {high}");
        assert!(shape.triangles.len() <= 60, "{}", shape.triangles.len());
        assert!(volume(&shape) > 0.0);
    }

    #[test]
    fn a_rock_is_solid_as_it_is() {
        let ball: Vec<_> = (0..=12)
            .map(|i| (i as f32 / 12.0 * PI).sin_cos())
            .map(|(across, up)| (1.0 - up, 1.5 * across, 0.0))
            .collect();
        let shape = Mesh::default().round(&ball).shape().expect("a rock");
        let (low, high) = bounds(&shape);
        assert!((high.x - 1.5).abs() < 0.1 && (low.z + 1.5).abs() < 0.1);
        assert!(low.y.abs() < 0.01 && (high.y - 2.0).abs() < 0.01);
        let true_volume = 4.0 / 3.0 * PI * 1.5 * 1.5;
        assert!((volume(&shape) / true_volume - 1.0).abs() < 0.15);
    }

    #[test]
    fn a_leaning_trunk_and_its_fork_are_followed() {
        let mesh = Mesh::default()
            .round(&[(0.0, 0.4, 0.0), (3.0, 0.35, 0.6), (6.0, 0.3, 1.2)])
            .round(&[(2.0, 0.2, 0.4), (6.0, 0.15, -1.4)]);
        let shape = mesh.shape().expect("a trunk");
        assert_eq!(shape.tubes.len(), 2);
        let (low, high) = bounds(&shape);
        assert!(high.x > 1.3 && low.x < -1.0, "{low} {high}");
    }

    #[test]
    fn what_is_thin_low_or_flat_is_not_solid() {
        assert_eq!(Mesh::default().leaves(60, 0.0).shape(), None, "a fern");
        let stalk = Mesh::default().round(&[(0.0, 0.02, 0.0), (1.0, 0.02, 0.0)]);
        assert_eq!(stalk.shape(), None, "a flower");
        let pebble = Mesh::default().round(&[(0.0, 0.0, 0.0), (0.05, 0.1, 0.0), (0.1, 0.0, 0.0)]);
        assert_eq!(pebble.shape(), None, "a pebble");
        assert_eq!(PlantShape::of(&[], &[]), None);
        let broken = [[f32::NAN, 0.0, 0.0], [0.0, 9.0, 0.0], [1.0, 0.0, 0.0]];
        assert_eq!(PlantShape::of(&broken, &[[0, 1, 2], [0, 1, 7]]), None);
    }

    /// A trunk whose texture has a seam has its vertices twice there, and an
    /// exporter may have rounded the two apart.
    #[test]
    fn a_seam_does_not_open_a_trunk() {
        let whole = Mesh::tree();
        let mut torn = Mesh::default();
        for triangle in &whole.triangles {
            let first = torn.vertices.len() as u32;
            let off = first as f32 * 0.37 % 1.0 * 1e-5;
            let corners = triangle.map(|i| whole.vertices[i as usize].map(|v| v + off));
            torn.vertices.extend(corners);
            torn.triangles.push([first, first + 1, first + 2]);
        }
        let [torn, whole] = [torn, whole].map(|mesh| mesh.shape().expect("a trunk"));
        assert_eq!(torn.triangles, whole.triangles);
        let mut corners = torn.vertices.iter().zip(&whole.vertices);
        assert!(corners.all(|(a, b)| a.distance(*b) < 1e-4));
    }
}
