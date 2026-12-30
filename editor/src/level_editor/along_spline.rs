//! "Place along spline": the chosen meshes set down every so many metres of the selected
//! object's spline, as one undo step. The curve is the splines plugin's
//! (`splines_api::SplineFrame`); without that plugin there is nothing to place along.

use foliage_component::stored::{PathOffset, PathPoint, plant_along};
use pulsar_scene_model::SceneWorldExt as _;
use pulsar_scenedb::{Entity, World};
use splines_api::{SplineCurve, SplineFrame};
use ui_level_editor::LevelEditorState;

use super::{domain, stroke};

/// The selected object, if it carries a spline.
pub fn selected_spline(world: &World) -> Option<Entity> {
    let splines = SplineCurve::resolve()?;
    let object = world.selected_entity()?;
    splines.on(world, object)?;
    Some(object)
}

/// How far along a curve `length` metres long each plant stands. A closed curve ends where it
/// starts, so it takes none there a second time.
fn distances(length: f32, spacing: f32, closed: bool) -> impl Iterator<Item = f32> {
    let steps = if length > 0.0 && spacing > 0.0 {
        // A whole number of spacings must not be lost to rounding.
        (length / spacing + 1e-4).floor() as usize
    } else {
        0
    };
    let ends_on_start = closed && (steps as f32 * spacing - length).abs() <= spacing * 1e-3;
    let count = if ends_on_start { steps } else { steps + 1 };
    (0..count).map(move |i| (i as f32 * spacing).min(length))
}

/// Places the plants and makes them an undo step.
pub fn place(state: &mut LevelEditorState) {
    let tool = domain(state);
    let spacing = tool.along_spacing_m;
    let offset = PathOffset {
        side: tool.along_offset_m,
        jitter: tool.along_jitter_m,
    };
    let plants = stroke::brush_plants(tool, &state.scene.world());
    if plants.is_empty() {
        tracing::warn!("Place along spline: no mesh is chosen");
        return;
    }
    let placed = {
        let mut world = state.scene.world_mut();
        let Some(splines) = SplineCurve::resolve() else {
            return;
        };
        let Some(object) = selected_spline(&world) else {
            tracing::warn!("Place along spline: the selected object has no spline");
            return;
        };
        let closed = splines
            .on(&world, object)
            .and_then(|spline| splines.closed.get(&world, spline).copied())
            .unwrap_or(false);
        let Some(frame) = SplineFrame::of(&mut world, &splines, object) else {
            return;
        };
        let points: Vec<PathPoint> = distances(frame.length(), spacing, closed)
            .filter_map(|distance| frame.at(distance))
            .map(|(at, direction)| PathPoint { at, direction })
            .collect();
        plant_along(&mut world, &points, &plants, offset)
    };
    if placed == 0 {
        tracing::warn!(
            "Place along spline: nothing placed (no ground under the curve, or no volume has a \
             type for the meshes)"
        );
    }
    stroke::finish(state, true);
}

#[cfg(test)]
mod tests {
    use super::distances;

    #[test]
    fn an_open_curve_is_planted_from_end_to_end_and_a_closed_one_once_round() {
        let open: Vec<f32> = distances(10.0, 2.5, false).collect();
        assert_eq!(open, [0.0, 2.5, 5.0, 7.5, 10.0]);
        let closed: Vec<f32> = distances(10.0, 2.5, true).collect();
        assert_eq!(closed, [0.0, 2.5, 5.0, 7.5]);
        let short: Vec<f32> = distances(10.0, 3.0, true).collect();
        assert_eq!(short, [0.0, 3.0, 6.0, 9.0]);
        assert_eq!(distances(0.0, 1.0, false).count(), 1);
    }
}
