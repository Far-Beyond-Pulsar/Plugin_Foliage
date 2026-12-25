//! The Foliage mode's brush tools: paint, scatter, replace type and erase. A drag (or a
//! scatter click) is one stroke, and the whole stroke is one undo step.

use foliage_component::stored::{BrushAction, BrushPlant};
use gpui::MouseButton;
use ui_level_editor::extend::ExtensionUndo;
use ui_level_editor::state::SceneDomain;
use ui_level_editor::{
    LevelEditorState, PointerKind, ToolModeContext, ToolPointerEvent, ToolPointerResult,
};

use super::foliage_sets::FoliageSelection;
use super::{FoliageDomain, FoliageTool, domain};

/// The brush's ray while the pointer moves over the viewport; anything else passes through.
pub fn on_pointer(event: &ToolPointerEvent, ctx: &mut ToolModeContext) -> ToolPointerResult {
    let gesture = gesture_of(
        event,
        domain(ctx.state).stroking,
        foliage_component::stored::gizmo_under_pointer(),
    );
    let (action, starts) = match gesture {
        Gesture::PassThrough => return ToolPointerResult::PassThrough,
        Gesture::EndStroke => {
            ctx.state.editor.plugins.get_mut::<FoliageDomain>().stroking = false;
            return ToolPointerResult::PassThrough;
        }
        Gesture::Hover => (BrushAction::Hover, false),
        Gesture::Stroke { starts } => match action_of(domain(ctx.state)) {
            Some(action) => (action, starts),
            None => return ToolPointerResult::PassThrough,
        },
    };
    let brush = ctx.state.editor.plugins.get_mut::<FoliageDomain>();
    brush.stroking |= starts;
    ToolPointerResult::Ray(foliage_component::stored::brush_ray(
        action,
        brush.foliage.radius_m,
    ))
}

/// What a pointer event means to the brush.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gesture {
    /// The viewport's own: camera, picking, box select or the gizmo.
    PassThrough,
    /// The button came up: the stroke (if any) is over.
    EndStroke,
    /// Show the brush.
    Hover,
    /// A stroke sample; `starts` on the press.
    Stroke { starts: bool },
}

/// Alt is the camera's, a Shift press draws a selection box and a press on a gizmo handle
/// drags it. A release always ends the stroke, whatever is held.
fn gesture_of(event: &ToolPointerEvent, stroking: bool, gizmo_under_pointer: bool) -> Gesture {
    let left = event.button == Some(MouseButton::Left);
    let mods = event.holding_mods;
    match event.kind {
        PointerKind::Up => Gesture::EndStroke,
        _ if mods.alt => Gesture::PassThrough,
        PointerKind::Down if left && !mods.shift && !gizmo_under_pointer => {
            Gesture::Stroke { starts: true }
        }
        // A drag belongs to the brush only if its press did.
        PointerKind::Drag if left && stroking => Gesture::Stroke { starts: false },
        PointerKind::Hover => Gesture::Hover,
        _ => Gesture::PassThrough,
    }
}

/// What the current tool does with the current palette; `None` when it has nothing to do.
fn action_of(domain: &FoliageDomain) -> Option<BrushAction> {
    match domain.foliage_tool {
        FoliageTool::Erase => Some(BrushAction::Erase(domain.foliage_erase_density.0)),
        FoliageTool::Paint | FoliageTool::Scatter => {
            let strength = domain.foliage_paint_density.0;
            let plants: Vec<BrushPlant> = domain
                .foliage_sets
                .paintable_members()
                .map(|(_, member)| {
                    let rules = member.placement;
                    BrushPlant {
                        mesh: member.mesh.clone(),
                        per_square_metre: rules.density * strength / 100.0,
                        scale: (rules.scale_min, rules.scale_max),
                        random_yaw: rules.random_yaw,
                        align_to_normal: rules.align_to_normal,
                        ground_offset: rules.ground_offset_m,
                    }
                })
                .collect();
            (!plants.is_empty()).then(|| {
                if domain.foliage_tool == FoliageTool::Scatter {
                    BrushAction::Scatter(plants)
                } else {
                    BrushAction::Paint(plants)
                }
            })
        }
        FoliageTool::Replace => {
            let library = &domain.foliage_sets;
            let Some(FoliageSelection::Member(set, member)) = library.selection else {
                return None;
            };
            let member = library.set(set)?.members.iter().find(|m| m.id == member)?;
            (!member.mesh.is_empty()).then(|| BrushAction::Replace(member.mesh.clone()))
        }
    }
}

/// Whether a stroke is down, or has changed plants no undo step holds yet.
pub fn in_progress(state: &LevelEditorState) -> bool {
    domain(state).stroking
        || foliage_component::stored::has_strokes()
        || foliage_component::stored::has_paint_strokes()
}

/// Makes the finished stroke one undo step (`force`: now, even with the button down).
pub fn finish(state: &mut LevelEditorState, force: bool) {
    if domain(state).stroking {
        if !force {
            return;
        }
        state.editor.plugins.get_mut::<FoliageDomain>().stroking = false;
    }
    let erased = foliage_component::stored::take_strokes(&mut state.scene.world_mut());
    if !erased.is_empty() {
        state
            .scene
            .commit_extension_edit(Box::new(EraseUndo(erased)));
        state.scene.bump_revision(true);
    }
    let painted = foliage_component::stored::take_paint_stroke(&mut state.scene.world_mut());
    if !painted.is_empty() {
        state
            .scene
            .commit_extension_edit(Box::new(PaintUndo(painted)));
        state.scene.bump_revision(true);
    }
}

/// An erase stroke's undo step: the numbers of the plants it removed, not the plants.
#[derive(Debug)]
struct EraseUndo(foliage_component::stored::ErasedStroke);

impl ExtensionUndo for EraseUndo {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.EraseFoliage").to_string()
    }
    fn undo(&mut self, scene: &mut SceneDomain) -> bool {
        self.0.apply(&mut scene.world_mut(), false)
    }
    fn redo(&mut self, scene: &mut SceneDomain) -> bool {
        self.0.apply(&mut scene.world_mut(), true)
    }
}

/// A paint, scatter or replace stroke's undo step.
#[derive(Debug)]
struct PaintUndo(foliage_component::stored::PaintStroke);

impl ExtensionUndo for PaintUndo {
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.Undo.PaintFoliage").to_string()
    }
    fn undo(&mut self, scene: &mut SceneDomain) -> bool {
        self.0.apply(&mut scene.world_mut(), false)
    }
    fn redo(&mut self, scene: &mut SceneDomain) -> bool {
        self.0.apply(&mut scene.world_mut(), true)
    }
}

#[cfg(test)]
mod tests {
    use gpui::Modifiers;

    use super::*;

    fn event(kind: PointerKind, mods: Modifiers) -> ToolPointerEvent {
        ToolPointerEvent {
            kind,
            button: (kind != PointerKind::Hover).then_some(MouseButton::Left),
            norm_x: 0.5,
            norm_y: 0.5,
            holding_mods: mods,
        }
    }

    fn plain(kind: PointerKind) -> ToolPointerEvent {
        event(kind, Modifiers::default())
    }

    #[test]
    fn a_plain_press_and_drag_paint() {
        let down = gesture_of(&plain(PointerKind::Down), false, false);
        assert_eq!(down, Gesture::Stroke { starts: true });
        let drag = gesture_of(&plain(PointerKind::Drag), true, false);
        assert_eq!(drag, Gesture::Stroke { starts: false });
    }

    #[test]
    fn a_shift_press_is_left_to_box_select_and_its_drag_too() {
        let shift = Modifiers {
            shift: true,
            ..Default::default()
        };
        let down = gesture_of(&event(PointerKind::Down, shift), false, false);
        assert_eq!(down, Gesture::PassThrough);
        let drag = gesture_of(&event(PointerKind::Drag, shift), false, false);
        assert_eq!(drag, Gesture::PassThrough);
    }

    #[test]
    fn a_press_on_a_gizmo_handle_drags_the_gizmo() {
        let down = gesture_of(&plain(PointerKind::Down), false, true);
        assert_eq!(down, Gesture::PassThrough);
        let drag = gesture_of(&plain(PointerKind::Drag), false, true);
        assert_eq!(drag, Gesture::PassThrough);
    }

    #[test]
    fn a_release_with_alt_held_still_ends_the_stroke() {
        let alt = Modifiers {
            alt: true,
            ..Default::default()
        };
        let up = gesture_of(&event(PointerKind::Up, alt), true, false);
        assert_eq!(up, Gesture::EndStroke);
        let down = gesture_of(&event(PointerKind::Down, alt), false, false);
        assert_eq!(down, Gesture::PassThrough);
    }
}
