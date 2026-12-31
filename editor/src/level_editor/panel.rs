//! Foliage dock panel: the brush and the meshes it puts down.
//!
//! The meshes are those the level's volumes hold in their files (the brush only puts down a
//! type a volume has); how each is scattered is the volume's own setting (its brush rules, in
//! the inspector). This panel picks the tool, sizes the brush and chooses which meshes a
//! stroke uses.

use gpui::*;
use rust_i18n::t;
use ui::{
    ActiveTheme, Disableable, Icon, IconName, Sizable,
    button::Button,
    checkbox::Checkbox,
    h_flex,
    input::{InputEvent, InputState, TextInput},
    v_flex,
};
use ui_common::{AssetPickedEvent, AssetPicker, AssetQuery};
use ui_level_editor::commands::{SceneCommand, execute_command};

use super::along_spline;
use super::convert::ConvertTrees;
use super::domain::{FoliageDomain, FoliageTool};
use super::kit::{SharedState, ToolSpec, section, stepper_row, tool_grid};
use super::types;
use super::{domain, edit_foliage};
use std::collections::BTreeSet;
use std::sync::Arc;

// Four tiles fit the default 380px terrain dock, including panel padding.
const MESH_TILE_SIZE: f32 = 72.0;

/// Everything the panel draws, for the frame pump's cheap diff.
#[derive(Clone, Debug, PartialEq)]
struct FoliageSignature {
    meshes: Vec<String>,
    skipped: BTreeSet<String>,
    selected: Option<String>,
    radius_m: f32,
    paint_density: f32,
    erase_density: f32,
    tool: FoliageTool,
    along_spacing_m: f32,
    along_offset_m: f32,
    along_jitter_m: f32,
    /// The selected object carries a spline.
    on_spline: bool,
    /// There is a volume to add a mesh to.
    has_volume: bool,
    /// Plants are edited here: not another machine's shared project.
    editable: bool,
    /// A new volume's file can be written here.
    writes_files: bool,
}

impl FoliageSignature {
    fn of(state: &SharedState) -> Self {
        let st = state.read();
        let tool = domain(&st);
        Self {
            meshes: foliage_component::stored::plant_meshes(&st.scene.world()),
            skipped: tool.skipped.clone(),
            selected: tool.selected.clone(),
            radius_m: tool.radius_m,
            paint_density: tool.paint_density.0,
            erase_density: tool.erase_density.0,
            tool: tool.tool,
            along_spacing_m: tool.along_spacing_m,
            along_offset_m: tool.along_offset_m,
            along_jitter_m: tool.along_jitter_m,
            on_spline: along_spline::selected_spline(&st.scene.world()).is_some(),
            has_volume: foliage_component::stored::type_target(&st.scene.world()).is_some(),
            editable: foliage_component::stored::plants_editable(),
            writes_files: foliage_component::stored::writes_project_files(),
        }
    }
}

pub struct FoliagePanel {
    state: SharedState,
    focus_handle: FocusHandle,
    last_signature: FoliageSignature,
    pump_started: bool,
    /// Only for the meshes' thumbnails; created on first render (needs a `Window`).
    picker: Option<Entity<AssetPicker>>,
    /// Chooses a mesh to add to a volume; created with `picker`.
    add_picker: Option<Entity<AssetPicker>>,
    /// Filters the meshes by name.
    search_input: Entity<InputState>,
    _subscriptions: Vec<Subscription>,
}

impl FoliagePanel {
    pub fn new(state: SharedState, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search_input = cx.new(|cx| {
            InputState::new(window, cx)
                .placeholder(t!("LevelEditor.FoliagePanel.Search").to_string())
        });
        let search_subscription = cx.subscribe_in(
            &search_input,
            window,
            |_this, _input, event: &InputEvent, _window, cx| {
                if matches!(event, InputEvent::Change) {
                    cx.notify();
                }
            },
        );
        let last_signature = FoliageSignature::of(&state);
        Self {
            state,
            focus_handle: cx.focus_handle(),
            last_signature,
            pump_started: false,
            picker: None,
            add_picker: None,
            search_input,
            _subscriptions: vec![search_subscription],
        }
    }

    fn start_pump(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.pump_started {
            return;
        }
        self.pump_started = true;
        ui_level_editor::extend::spawn_frame_pump(&cx.entity(), window, |this, _window, cx| {
            let signature = FoliageSignature::of(&this.state);
            if signature != this.last_signature {
                this.last_signature = signature;
                cx.notify();
            }
        });
    }

    fn ensure_picker(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.picker.is_some() {
            return;
        }
        let project_root = engine_state::get_project_path().map(std::path::PathBuf::from);
        let queries = ["mesh", "fbx", "gltf", "glb", "obj"]
            .into_iter()
            .map(AssetQuery::extension)
            .collect();
        let picker = cx.new(|cx| {
            AssetPicker::new(
                String::new(),
                vec![],
                project_root.clone(),
                queries,
                window,
                cx,
            )
        });
        cx.observe(&picker, |_, _, cx| cx.notify()).detach();
        self.picker = Some(picker);
        // Only native meshes are drawn as stored plants.
        let queries = vec![AssetQuery::extension("mesh")];
        let add_picker =
            cx.new(|cx| AssetPicker::new(String::new(), vec![], project_root, queries, window, cx));
        self._subscriptions.push(cx.subscribe(
            &add_picker,
            |this, picker, _: &AssetPickedEvent, cx| {
                let mesh = picker.read(cx).selected_path().to_string();
                picker.update(cx, |picker, _| picker.set_selected_path(String::new()));
                if mesh.is_empty() {
                    return;
                }
                // Its own statement: a guard in the `match` would still hold the
                // lock in the arm that writes again, and the editor would hang.
                let added = types::add_mesh(&mut this.state.write(), &mesh);
                match added {
                    Ok(()) => edit_foliage(&mut this.state.write(), |foliage| {
                        foliage.skipped.remove(&mesh);
                        foliage.selected = Some(mesh);
                    }),
                    Err(error) => tracing::warn!("Add foliage mesh: {error}"),
                }
                cx.notify();
            },
        ));
        self.add_picker = Some(add_picker);
    }

    fn render_mesh(
        &self,
        mesh: &str,
        snapshot: &FoliageSignature,
        theme: &ui::Theme,
        cx: &App,
    ) -> impl IntoElement {
        let thumbnail = self
            .picker
            .as_ref()
            .and_then(|picker| picker.read(cx).thumbnail_for_path(mesh));
        let selected = snapshot.selected.as_deref() == Some(mesh);
        let used = !snapshot.skipped.contains(mesh);
        let name = mesh.rsplit(['/', '\\']).next().unwrap_or(mesh).to_string();
        let enabled = {
            let state = self.state.clone();
            let mesh = mesh.to_string();
            Checkbox::new(SharedString::from(format!("foliage_use_{mesh}")))
                .checked(used)
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    edit_foliage(&mut state.write(), |foliage| foliage.toggle(&mesh));
                })
        };
        let select_state = self.state.clone();
        let select_mesh = mesh.to_string();
        v_flex()
            .id(SharedString::from(format!("foliage_mesh_{mesh}")))
            .w(px(MESH_TILE_SIZE))
            .flex_shrink_0()
            .gap_1()
            .cursor_pointer()
            .on_click(move |_, _, _| {
                edit_foliage(&mut select_state.write(), |foliage| {
                    foliage.selected = Some(select_mesh.clone());
                });
            })
            .child(
                div()
                    .relative()
                    .size(px(MESH_TILE_SIZE))
                    .overflow_hidden()
                    .rounded_md()
                    .border_1()
                    .border_color(if selected {
                        theme.primary
                    } else {
                        theme.border
                    })
                    .bg(theme.background)
                    .child(
                        div()
                            .size_full()
                            .flex()
                            .items_center()
                            .justify_center()
                            .child(match thumbnail {
                                Some(image) => img(image)
                                    .size_full()
                                    .object_fit(ObjectFit::Contain)
                                    .into_any_element(),
                                None => Icon::new(IconName::Cube)
                                    .size_8()
                                    .text_color(theme.muted_foreground)
                                    .into_any_element(),
                            }),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_1()
                            .left_1()
                            .p_1()
                            .rounded_sm()
                            .bg(theme.background.opacity(0.9))
                            .child(enabled),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .text_xs()
                    .text_ellipsis()
                    .text_color(if selected {
                        theme.primary
                    } else {
                        theme.foreground
                    })
                    .child(name),
            )
    }
}

impl EventEmitter<ui::dock::PanelEvent> for FoliagePanel {}

ui_common::panel_boilerplate!(FoliagePanel);

impl Render for FoliagePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        gpui::render_stats::count("terrain foliage panel: render");
        let _t = gpui::render_stats::scope("terrain foliage panel: render");

        self.start_pump(window, cx);
        self.ensure_picker(window, cx);
        self.last_signature = FoliageSignature::of(&self.state);

        let snapshot = self.last_signature.clone();
        let state = self.state.clone();
        let theme = cx.theme().clone();

        let search = self
            .search_input
            .read(cx)
            .text()
            .to_string()
            .trim()
            .to_lowercase();
        let visible: Vec<&String> = snapshot
            .meshes
            .iter()
            .filter(|mesh| search.is_empty() || mesh.to_lowercase().contains(&search))
            .collect();

        if let Some(picker) = &self.picker {
            picker.update(cx, |picker, cx| {
                for mesh in &visible {
                    picker.request_thumbnail(mesh, cx);
                }
            });
        }

        let tool = |id: &'static str,
                    icon: IconName,
                    label_key: &'static str,
                    which: FoliageTool|
         -> ToolSpec {
            ToolSpec {
                id,
                icon,
                label_key,
                active: snapshot.tool == which,
                apply: Arc::new(move |domain| domain.tool = which),
            }
        };

        let convert = {
            let state = state.clone();
            Button::new("foliage_convert")
                .label(t!("LevelEditor.FoliagePanel.Convert"))
                .small()
                .tooltip(t!("LevelEditor.FoliagePanel.ConvertTip").to_string())
                .on_click(move |_, _, _| {
                    let result = execute_command(
                        &mut state.write(),
                        SceneCommand::Extension(Box::new(ConvertTrees)),
                    );
                    if !result.changed {
                        tracing::warn!("Convert trees: {}", result.no_op_reason);
                    }
                })
        };

        let brush = v_flex()
            .w_full()
            .gap_2()
            .p_3()
            .rounded_md()
            .border_1()
            .border_color(theme.border.opacity(0.65))
            .bg(theme.muted.opacity(0.06))
            .child(section(
                &theme,
                "LevelEditor.FoliagePanel.Section.BrushOptions",
            ))
            .child(tool_grid(
                &theme,
                state.clone(),
                vec![
                    tool(
                        "paint",
                        IconName::Leaf,
                        "LevelEditor.FoliagePanel.Tool.Paint",
                        FoliageTool::Paint,
                    ),
                    tool(
                        "scatter",
                        IconName::Plus,
                        "LevelEditor.FoliagePanel.Tool.Scatter",
                        FoliageTool::Scatter,
                    ),
                    tool(
                        "replace",
                        IconName::Refresh,
                        "LevelEditor.FoliagePanel.Tool.Replace",
                        FoliageTool::Replace,
                    ),
                    tool(
                        "erase",
                        IconName::Bin,
                        "LevelEditor.FoliagePanel.Tool.Erase",
                        FoliageTool::Erase,
                    ),
                ],
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_radius".into(),
                t!("LevelEditor.TerrainPanel.BrushSize").to_string(),
                snapshot.radius_m,
                1.0,
                64.0,
                0.5,
                FoliageDomain::set_radius,
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_paint_density".into(),
                t!("LevelEditor.FoliagePanel.PaintDensity").to_string(),
                snapshot.paint_density,
                0.0,
                1.0,
                0.05,
                |domain, value| domain.paint_density.set(value),
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_erase_density".into(),
                t!("LevelEditor.FoliagePanel.EraseDensity").to_string(),
                snapshot.erase_density,
                0.0,
                1.0,
                0.05,
                |domain, value| domain.erase_density.set(value),
            ))
            .child(convert);

        let place = {
            let state = state.clone();
            Button::new("foliage_along_spline")
                .label(t!("LevelEditor.FoliagePanel.AlongSpline.Place"))
                .small()
                .disabled(!snapshot.on_spline || snapshot.meshes.is_empty())
                .tooltip(t!("LevelEditor.FoliagePanel.AlongSpline.PlaceTip").to_string())
                .on_click(move |_, _, _| along_spline::place(&mut state.write()))
        };
        let along = v_flex()
            .w_full()
            .gap_2()
            .p_3()
            .rounded_md()
            .border_1()
            .border_color(theme.border.opacity(0.65))
            .bg(theme.muted.opacity(0.06))
            .child(section(
                &theme,
                "LevelEditor.FoliagePanel.Section.AlongSpline",
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_along_spacing".into(),
                t!("LevelEditor.FoliagePanel.AlongSpline.Spacing").to_string(),
                snapshot.along_spacing_m,
                0.25,
                100.0,
                0.25,
                FoliageDomain::set_along_spacing,
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_along_offset".into(),
                t!("LevelEditor.FoliagePanel.AlongSpline.Offset").to_string(),
                snapshot.along_offset_m,
                -50.0,
                50.0,
                0.5,
                FoliageDomain::set_along_offset,
            ))
            .child(stepper_row(
                state.clone(),
                cx,
                "foliage_along_jitter".into(),
                t!("LevelEditor.FoliagePanel.AlongSpline.Jitter").to_string(),
                snapshot.along_jitter_m,
                0.0,
                20.0,
                0.25,
                FoliageDomain::set_along_jitter,
            ))
            .child(place);

        let mut meshes = h_flex().w_full().min_w_0().flex_wrap().gap_1p5();
        for mesh in &visible {
            meshes = meshes.child(self.render_mesh(mesh, &snapshot, &theme, cx));
        }
        let empty = snapshot
            .meshes
            .is_empty()
            .then(|| t!("LevelEditor.FoliagePanel.NoTypes"))
            .or_else(|| {
                visible
                    .is_empty()
                    .then(|| t!("LevelEditor.FoliagePanel.NoSearchResults"))
            });

        let new_volume = {
            let state = state.clone();
            Button::new("foliage_new_volume")
                .label(t!("LevelEditor.FoliagePanel.NewVolume"))
                .small()
                .tooltip(t!("LevelEditor.FoliagePanel.NewVolumeTip").to_string())
                .on_click(move |_, _, _| {
                    let result = types::new_volume(&mut state.write());
                    if !result.changed {
                        tracing::warn!("New foliage volume: {}", result.no_op_reason);
                    }
                })
        };
        let host_only = (!snapshot.editable).then(|| {
            div()
                .w_full()
                .p_3()
                .rounded_md()
                .bg(theme.muted.opacity(0.08))
                .text_sm()
                .text_color(theme.muted_foreground)
                .child(t!("LevelEditor.FoliagePanel.HostOnly").to_string())
        });
        let mut add = h_flex()
            .w_full()
            .min_w_0()
            .gap_2()
            .children(snapshot.writes_files.then_some(new_volume));
        if let Some(picker) = self.add_picker.clone().filter(|_| snapshot.has_volume) {
            add = add.child(AssetPicker::control(
                picker,
                "foliage_add_mesh",
                Corner::TopLeft,
                Button::new("foliage_add_mesh_trigger").small(),
                t!("LevelEditor.FoliagePanel.AddMesh").to_string(),
            ));
        }

        let content = v_flex()
            .id("foliage-panel-scroll")
            .size_full()
            .min_h_0()
            .flex_1()
            .overflow_y_scroll()
            .p_3()
            .gap_3()
            .children(host_only)
            .child(brush)
            .child(along)
            .child(section(&theme, "LevelEditor.FoliagePanel.Section.Meshes"))
            .children(snapshot.editable.then_some(add))
            .child(
                h_flex()
                    .w_full()
                    .items_center()
                    .gap_2()
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .border_1()
                    .border_color(theme.border.opacity(0.65))
                    .bg(theme.background.opacity(0.35))
                    .child(
                        Icon::new(IconName::Search)
                            .size_3p5()
                            .text_color(theme.muted_foreground),
                    )
                    .child(TextInput::new(&self.search_input).flex_1()),
            )
            .child(match empty {
                Some(text) => div()
                    .w_full()
                    .p_4()
                    .rounded_md()
                    .bg(theme.muted.opacity(0.08))
                    .text_sm()
                    .text_color(theme.muted_foreground)
                    .child(text.to_string())
                    .into_any_element(),
                None => meshes.into_any_element(),
            });

        v_flex()
            .size_full()
            .min_h_0()
            .bg(theme.sidebar)
            .child(content)
    }
}

impl ui::dock::Panel for FoliagePanel {
    fn panel_name(&self) -> &'static str {
        "terrain.foliage"
    }

    fn title(&self, _window: &Window, _cx: &App) -> AnyElement {
        t!("LevelEditor.FoliagePanel.Title")
            .to_string()
            .into_any_element()
    }
}
