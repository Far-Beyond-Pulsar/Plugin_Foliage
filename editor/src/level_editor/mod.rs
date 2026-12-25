//! Foliage in the level editor, which the plugin's root crate registers
//! through the level editor's extension points (`ui_level_editor::extend`):
//! - the **Foliage** tool mode: the palette of foliage sets and its brush
//!   ([`panel::FoliageSetsPanel`]), another engine's Foliage mode beside its
//!   Landscape mode (the voxel worlds' Terrain mode is the voxel plugin's);
//! - the palette saved with the level (the level file's editor section,
//!   key `foliage_sets`);
//! - the level's global wind ([`wind`]): its Create entry and World Settings
//!   section.

pub mod brush;
pub mod convert;
pub mod foliage_sets;
pub mod panel;
pub mod stroke;
pub mod wind;

use std::sync::{Arc, LazyLock};

use gpui::AppContext as _;
use ui_level_editor::{
    LevelEditorState, ModeLayout, ModePanelContext, StatusReadout, ToolMode, ToolModeContext,
    ToolModeId, ToolPointerEvent, ToolPointerResult,
};

pub use brush::{FoliageBrush, FoliageDomain, FoliageTool};

ui_level_editor::plugin_state!(FoliageDomain);

/// The foliage tool's state (its default before the tool was used).
pub fn domain(state: &LevelEditorState) -> &FoliageDomain {
    static DEFAULT: LazyLock<FoliageDomain> = LazyLock::new(FoliageDomain::default);
    state
        .editor
        .plugins
        .get::<FoliageDomain>()
        .unwrap_or(&DEFAULT)
}

/// Edit the foliage tool's state. The palette saves with the level, so a
/// change to it marks the level unsaved.
pub fn edit_foliage(state: &mut LevelEditorState, edit: impl FnOnce(&mut FoliageDomain)) {
    let foliage = state.editor.plugins.get_mut::<FoliageDomain>();
    let before = foliage.foliage_sets.clone();
    edit(foliage);
    if before != foliage.foliage_sets {
        state.scene.has_unsaved_changes = true;
    }
}

// ── The Foliage mode ────────────────────────────────────────────────────────

/// The Foliage mode's id.
pub const FOLIAGE_MODE: ToolModeId = ToolModeId("foliage");

#[derive(Clone, Copy, Default)]
pub struct FoliageMode;

impl ToolMode for FoliageMode {
    fn id(&self) -> ToolModeId {
        FOLIAGE_MODE
    }
    fn label(&self) -> String {
        rust_i18n::t!("LevelEditor.ToolMode.Foliage").to_string()
    }
    fn icon(&self) -> ui::IconName {
        ui::IconName::Leaf
    }
    fn description(&self) -> String {
        rust_i18n::t!("LevelEditor.ToolMode.FoliageDesc").to_string()
    }
    fn on_mode_entered(&mut self, _ctx: &mut ToolModeContext) {}
    fn on_mode_exited(&mut self, ctx: &mut ToolModeContext) {
        // A mode switched with the button down sends no release here: end the
        // stroke, so it still becomes an undo step.
        ctx.state.editor.plugins.get_mut::<FoliageDomain>().stroking = false;
        foliage_component::stored::clear_brush_ring();
    }
    fn layout(&self) -> ModeLayout {
        ModeLayout {
            show_right_dock: true,
            dock_width: Some(380.0),
        }
    }
    fn build_panels(
        &self,
        ctx: &mut ModePanelContext<'_, '_>,
    ) -> Vec<Arc<dyn ui::dock::PanelView>> {
        let state = ctx.state.clone();
        let window = &mut *ctx.window;
        let panel = ctx
            .cx
            .new(|cx| panel::FoliageSetsPanel::new(state, window, cx));
        vec![Arc::new(panel)]
    }
    fn status(&self, _ctx: &ToolModeContext) -> Option<StatusReadout> {
        Some(StatusReadout {
            text: rust_i18n::t!("LevelEditor.Terrain.Status").to_string(),
            tooltip: Some(rust_i18n::t!("LevelEditor.Terrain.NavigationHint").to_string()),
        })
    }
    fn on_pointer(
        &mut self,
        event: &ToolPointerEvent,
        ctx: &mut ToolModeContext,
    ) -> ToolPointerResult {
        stroke::on_pointer(event, ctx)
    }
    fn clone_box(&self) -> Box<dyn ToolMode> {
        Box::new(*self)
    }
}

/// A new Foliage mode (its tool mode registration's factory).
pub fn foliage_mode() -> Box<dyn ToolMode> {
    Box::new(FoliageMode)
}

// ── The palette in the level file ───────────────────────────────────────────

/// The level file's editor section key the palette saves under.
pub const FOLIAGE_SETS_KEY: &str = "foliage_sets";

/// The palette to save with the level.
pub fn save_foliage_sets(state: &LevelEditorState) -> Option<serde_json::Value> {
    serde_json::to_value(&domain(state).foliage_sets).ok()
}

/// Restores the palette a level saved (an empty one when it saved none or
/// its section does not read).
pub fn load_foliage_sets(state: &mut LevelEditorState, value: Option<&serde_json::Value>) {
    let library = value
        .and_then(|value| {
            serde_json::from_value::<foliage_sets::FoliageSetLibrary>(value.clone())
                .map_err(|error| tracing::warn!("Foliage palette not read: {error}"))
                .ok()
        })
        .unwrap_or_default();
    state.editor.plugins.get_mut::<FoliageDomain>().foliage_sets = library;
}

// ── The panel kit, in this plugin's text and state ──────────────────────────

/// The level editor's panel kit (`ui_level_editor::extend::panel_kit`) over
/// the foliage tool's state, with this plugin's text.
pub(crate) mod kit {
    use std::sync::Arc;

    use gpui::{Context, IntoElement};
    use ui::IconName;
    use ui_level_editor::extend::panel_kit;

    pub use panel_kit::SharedState;

    use super::{FoliageDomain, edit_foliage};

    pub fn section(theme: &ui::Theme, label_key: &'static str) -> impl IntoElement {
        panel_kit::section(theme, rust_i18n::t!(label_key).to_string())
    }

    pub struct ToolSpec {
        pub id: &'static str,
        pub icon: IconName,
        pub label_key: &'static str,
        pub active: bool,
        pub apply: Arc<dyn Fn(&mut FoliageDomain) + Send + Sync>,
    }

    pub fn tool_grid(
        theme: &ui::Theme,
        state: SharedState,
        tools: Vec<ToolSpec>,
    ) -> impl IntoElement {
        let tools = tools
            .into_iter()
            .map(|tool| {
                let apply = tool.apply;
                panel_kit::ToolSpec {
                    id: tool.id,
                    icon: tool.icon,
                    label: rust_i18n::t!(tool.label_key).to_string(),
                    active: tool.active,
                    apply: Arc::new(move |state| edit_foliage(state, |foliage| apply(foliage))),
                }
            })
            .collect();
        panel_kit::tool_grid(theme, state, tools)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stepper_row<V, F>(
        state: SharedState,
        cx: &mut Context<V>,
        control_id: String,
        label: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        apply: F,
    ) -> impl IntoElement
    where
        V: 'static,
        F: Fn(&mut FoliageDomain, f32) + Clone + Send + Sync + 'static,
    {
        panel_kit::stepper_row(
            state,
            cx,
            control_id,
            label,
            value,
            min,
            max,
            step,
            move |state, value| edit_foliage(state, |foliage| apply(foliage, value)),
        )
    }

    pub fn checkbox_row<F>(
        state: SharedState,
        control_id: String,
        label: String,
        checked: bool,
        apply: F,
    ) -> impl IntoElement
    where
        F: Fn(&mut FoliageDomain, bool) + Send + Sync + 'static,
    {
        panel_kit::checkbox_row(state, control_id, label, checked, move |state, on| {
            edit_foliage(state, |foliage| apply(foliage, on))
        })
    }
}
