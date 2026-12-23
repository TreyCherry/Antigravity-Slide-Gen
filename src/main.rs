#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod generator;
mod prompts;
mod puzzle;
mod qwen3;
mod unified_ldm;

use std::path::PathBuf;
use std::time::Duration;

use eframe::egui::{self, Color32, ColorImage, CornerRadius, Key, Sense, Stroke, TextureHandle, Vec2};

use generator::{load_history, BackgroundGenerator};
use puzzle::{Puzzle, BOARD_SIZE, GRID_SIZE};

const UI_HEIGHT: f32 = 136.0;
const WINDOW_WIDTH: f32 = BOARD_SIZE as f32;
const WINDOW_HEIGHT: f32 = BOARD_SIZE as f32 + UI_HEIGHT;
const MIN_WINDOW_WIDTH: f32 = 380.0;
const MIN_WINDOW_HEIGHT: f32 = 256.0 + UI_HEIGHT;

const BG_PANEL: Color32 = Color32::from_rgb(238, 240, 244);
const BTN_IDLE: Color32 = Color32::from_rgb(205, 210, 218);
const BTN_READY: Color32 = Color32::from_rgb(165, 220, 175);
const BTN_DISABLED: Color32 = Color32::from_rgb(225, 227, 230);
const ACCENT: Color32 = Color32::from_rgb(65, 115, 210);
const MYSTERY_ACCENT: Color32 = Color32::from_rgb(120, 82, 190);
const INK: Color32 = Color32::from_rgb(20, 20, 24);
const MUTED: Color32 = Color32::from_rgb(95, 100, 110);

#[derive(Clone, Copy, PartialEq, Eq)]
enum AppMode {
    Custom,
    Mystery,
}

fn app_base_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")))
}

struct GenSlideApp {
    history_dir: PathBuf,
    prompts_path: PathBuf,
    history: Vec<PathBuf>,
    history_idx: Option<usize>,
    puzzle: Puzzle,
    board_texture: Option<TextureHandle>,
    board_dirty: bool,

    mode: AppMode,
    prompt: String,
    locked_prompt: Option<String>,
    current_mystery_prompt: Option<String>,
    mystery_revealed: bool,
    generator: BackgroundGenerator,
}

impl GenSlideApp {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let mut visuals = egui::Visuals::light();
        visuals.panel_fill = BG_PANEL;
        cc.egui_ctx.set_visuals(visuals);

        let base_dir = app_base_dir();
        let models_dir = base_dir.join("models");
        let history_dir = base_dir.join("history");
        let prompts_path = base_dir.join(prompts::PROMPTS_FILENAME);
        let fallback_image = base_dir.join("test.png");

        prompts::ensure_prompts_file(&prompts_path);

        let history = load_history(&history_dir);
        let history_idx = if history.is_empty() {
            None
        } else {
            Some(history.len() - 1)
        };

        let initial_path = history_idx
            .and_then(|i| history.get(i).cloned())
            .or_else(|| fallback_image.exists().then_some(fallback_image));

        let puzzle = Puzzle::from_path(initial_path.as_deref());
        let generator = BackgroundGenerator::start(models_dir, history_dir.clone());

        // Start locked by default in Custom mode and immediately pre-generate the next puzzle.
        let initial_prompt = "Sci-fi photo, robot working on laptop".to_string();
        generator.request(&initial_prompt, true, false);

        Self {
            history_dir,
            prompts_path,
            history,
            history_idx,
            puzzle,
            board_texture: None,
            board_dirty: true,
            mode: AppMode::Custom,
            locked_prompt: Some(initial_prompt.clone()),
            prompt: initial_prompt,
            current_mystery_prompt: None,
            mystery_revealed: false,
            generator,
        }
    }

    fn is_custom_prompt_locked(&self) -> bool {
        let cleaned = self.prompt.trim();
        !cleaned.is_empty() && self.locked_prompt.as_deref() == Some(cleaned)
    }

    fn lock_in_prompt(&mut self) {
        let cleaned = self.prompt.trim().to_string();
        if cleaned.is_empty() {
            return;
        }
        let is_new_prompt = self.locked_prompt.as_deref() != Some(cleaned.as_str());
        self.locked_prompt = Some(cleaned.clone());
        if is_new_prompt || (!self.generator.is_busy() && !self.generator.has_ready()) {
            self.generator.request(&cleaned, true, false);
        }
    }

    fn queue_next_mystery(&self) {
        let secret = prompts::random_prompt_from_path(&self.prompts_path);
        self.generator.request(&secret, true, true);
    }

    fn toggle_mode(&mut self) {
        match self.mode {
            AppMode::Custom => {
                self.mode = AppMode::Mystery;
                // Immediately roll and pre-generate a mystery puzzle in advance.
                self.queue_next_mystery();
            }
            AppMode::Mystery => {
                self.mode = AppMode::Custom;
                // If custom prompt is still locked, resume pre-generating for it;
                // otherwise cancel any stale mystery job and wait for Lock In.
                if self.is_custom_prompt_locked() {
                    if let Some(locked) = self.locked_prompt.clone() {
                        self.generator.request(&locked, true, false);
                    }
                } else {
                    self.generator.cancel_pending();
                }
            }
        }
    }

    fn load_puzzle_path(&mut self, path: &PathBuf) {
        self.puzzle = Puzzle::from_path(Some(path.as_path()));
        self.board_dirty = true;
    }

    fn sync_board_texture(&mut self, ctx: &egui::Context) {
        if !self.board_dirty && self.board_texture.is_some() {
            return;
        }
        let rgba = self.puzzle.render_rgba();
        let color_image = ColorImage::from_rgba_unmultiplied([BOARD_SIZE, BOARD_SIZE], &rgba);
        match &mut self.board_texture {
            Some(tex) => tex.set(color_image, egui::TextureOptions::LINEAR),
            None => {
                self.board_texture =
                    Some(ctx.load_texture("puzzle_board", color_image, egui::TextureOptions::LINEAR));
            }
        }
        self.board_dirty = false;
    }
}

fn styled_button(
    ui: &mut egui::Ui,
    size: Vec2,
    label: &str,
    bg: Color32,
    fg: Color32,
    enabled: bool,
) -> egui::Response {
    let btn = egui::Button::new(egui::RichText::new(label).color(fg).size(15.0))
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, INK))
        .corner_radius(CornerRadius::same(5))
        .min_size(size);
    ui.add_enabled(enabled, btn)
}

impl eframe::App for GenSlideApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        if self.generator.is_busy() || self.generator.is_initializing() {
            ctx.request_repaint_after(Duration::from_millis(100));
        }

        if self.puzzle.is_solved() {
            self.puzzle.complete_image();
            self.board_dirty = true;
            if self.current_mystery_prompt.is_some() {
                self.mystery_revealed = true;
            }
        }
        self.sync_board_texture(ctx);

        // Allow arrow-key / WASD tile sliding when the prompt input doesn't have focus
        if !ctx.wants_keyboard_input() {
            let moved = ctx.input(|i| {
                if i.key_pressed(Key::ArrowUp) || i.key_pressed(Key::W) {
                    Some((0, -1))
                } else if i.key_pressed(Key::ArrowDown) || i.key_pressed(Key::S) {
                    Some((0, 1))
                } else if i.key_pressed(Key::ArrowLeft) || i.key_pressed(Key::A) {
                    Some((-1, 0))
                } else if i.key_pressed(Key::ArrowRight) || i.key_pressed(Key::D) {
                    Some((1, 0))
                } else {
                    None
                }
            });
            if let Some((dx, dy)) = moved {
                if self.puzzle.slide_direction(dx, dy) {
                    self.board_dirty = true;
                }
            }
        }

        // --- Control Panel (docked to bottom, responsive width) ---
        egui::TopBottomPanel::bottom("control_panel")
            .resizable(false)
            .exact_height(UI_HEIGHT)
            .frame(
                egui::Frame::NONE
                    .fill(BG_PANEL)
                    .inner_margin(egui::Margin::symmetric(10, 10)),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::new(8.0, 8.0);
                let panel_w = ui.available_width();

                // Row 1: Mode toggle | Prompt box (or Mystery banner) | Action button
                ui.horizontal(|ui| {
                    let mode_btn_w = 78.0;
                    let action_btn_w = 86.0;
                    let middle_w = (panel_w - mode_btn_w - action_btn_w - 16.0).max(80.0);

                    let (mode_label, mode_bg, mode_fg) = match self.mode {
                        AppMode::Custom => ("Custom", BTN_IDLE, INK),
                        AppMode::Mystery => ("Mystery", MYSTERY_ACCENT, Color32::WHITE),
                    };
                    let mode_resp = styled_button(
                        ui,
                        Vec2::new(mode_btn_w, 32.0),
                        mode_label,
                        mode_bg,
                        mode_fg,
                        true,
                    )
                    .on_hover_text(match self.mode {
                        AppMode::Custom => "Switch to Mystery mode (random hidden prompts)",
                        AppMode::Mystery => "Switch back to Custom prompt mode",
                    });
                    if mode_resp.clicked() {
                        self.toggle_mode();
                    }

                    match self.mode {
                        AppMode::Custom => {
                            let edit = egui::TextEdit::singleline(&mut self.prompt)
                                .desired_width(middle_w)
                                .margin(egui::Margin::symmetric(8, 6))
                                .font(egui::FontId::proportional(15.0));
                            let resp = ui.add_sized(Vec2::new(middle_w, 32.0), edit);
                            if resp.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter)) {
                                self.lock_in_prompt();
                            }

                            let cleaned = self.prompt.trim();
                            let prompt_is_new = !cleaned.is_empty()
                                && self.locked_prompt.as_deref() != Some(cleaned);
                            let can_generate_same = !cleaned.is_empty()
                                && !prompt_is_new
                                && !self.generator.is_busy()
                                && !self.generator.has_ready();

                            let (label, bg, fg, enabled) = if prompt_is_new {
                                ("Lock In", ACCENT, Color32::WHITE, true)
                            } else if can_generate_same {
                                ("Generate", BTN_IDLE, INK, true)
                            } else if !cleaned.is_empty() {
                                ("Locked", BTN_DISABLED, MUTED, false)
                            } else {
                                ("Lock In", BTN_DISABLED, MUTED, false)
                            };

                            if styled_button(
                                ui,
                                Vec2::new(action_btn_w, 32.0),
                                label,
                                bg,
                                fg,
                                enabled,
                            )
                            .clicked()
                            {
                                self.lock_in_prompt();
                            }
                        }
                        AppMode::Mystery => {
                            let mut display_text = match &self.current_mystery_prompt {
                                Some(p) if self.mystery_revealed => p.clone(),
                                Some(_) => "Mystery prompt hidden — solve to reveal!".to_string(),
                                None => "Mystery mode — start next puzzle to play!".to_string(),
                            };
                            let text_color = if self.mystery_revealed { INK } else { MUTED };
                            let display_box = egui::TextEdit::singleline(&mut display_text)
                                .desired_width(middle_w)
                                .margin(egui::Margin::symmetric(8, 6))
                                .font(egui::FontId::proportional(14.5))
                                .text_color(text_color)
                                .interactive(self.mystery_revealed);
                            let resp = ui.add_sized(Vec2::new(middle_w, 32.0), display_box);
                            if self.mystery_revealed {
                                if let Some(p) = &self.current_mystery_prompt {
                                    resp.on_hover_text(p);
                                }
                            }

                            let can_reveal =
                                self.current_mystery_prompt.is_some() && !self.mystery_revealed;
                            if can_reveal {
                                if styled_button(
                                    ui,
                                    Vec2::new(action_btn_w, 32.0),
                                    "Reveal",
                                    BTN_IDLE,
                                    INK,
                                    true,
                                )
                                .on_hover_text("Peek at the current mystery puzzle's prompt")
                                .clicked()
                                {
                                    self.mystery_revealed = true;
                                }
                            } else if styled_button(
                                ui,
                                Vec2::new(action_btn_w, 32.0),
                                "Reroll",
                                BTN_IDLE,
                                INK,
                                true,
                            )
                            .on_hover_text("Roll a new secret prompt for the next puzzle")
                            .clicked()
                            {
                                self.queue_next_mystery();
                            }
                        }
                    }
                });

                // Row 2: < Prev | Next > | Start Next Puzzle
                ui.horizontal(|ui| {
                    let has_prev = self.history_idx.is_some_and(|i| i > 0);
                    let has_next = self
                        .history_idx
                        .is_some_and(|i| i + 1 < self.history.len());
                    let nav_btn_w = (panel_w * 0.19).clamp(72.0, 110.0);

                    if styled_button(
                        ui,
                        Vec2::new(nav_btn_w, 34.0),
                        "< Prev",
                        if has_prev { BTN_IDLE } else { BTN_DISABLED },
                        if has_prev { INK } else { MUTED },
                        has_prev,
                    )
                    .clicked()
                    {
                        if let Some(idx) = self.history_idx {
                            let new_idx = idx.saturating_sub(1);
                            self.history_idx = Some(new_idx);
                            self.current_mystery_prompt = None;
                            self.mystery_revealed = false;
                            if let Some(path) = self.history.get(new_idx).cloned() {
                                self.load_puzzle_path(&path);
                            }
                        }
                    }

                    if styled_button(
                        ui,
                        Vec2::new(nav_btn_w, 34.0),
                        "Next >",
                        if has_next { BTN_IDLE } else { BTN_DISABLED },
                        if has_next { INK } else { MUTED },
                        has_next,
                    )
                    .clicked()
                    {
                        if let Some(idx) = self.history_idx {
                            let new_idx = (idx + 1).min(self.history.len() - 1);
                            self.history_idx = Some(new_idx);
                            self.current_mystery_prompt = None;
                            self.mystery_revealed = false;
                            if let Some(path) = self.history.get(new_idx).cloned() {
                                self.load_puzzle_path(&path);
                            }
                        }
                    }

                    let next_btn_w = (panel_w - nav_btn_w * 2.0 - 16.0).max(120.0);
                    let (next_label, next_bg, next_fg, next_enabled) =
                        if self.generator.has_ready() {
                            ("Start Next Puzzle (Ready!)", BTN_READY, INK, true)
                        } else if self.generator.is_busy() {
                            ("Generating Next...", BTN_DISABLED, MUTED, false)
                        } else {
                            ("Start Next Puzzle", BTN_DISABLED, MUTED, false)
                        };

                    if styled_button(
                        ui,
                        Vec2::new(next_btn_w, 34.0),
                        next_label,
                        next_bg,
                        next_fg,
                        next_enabled,
                    )
                    .clicked()
                    {
                        if let Some(ready) = self.generator.pop_ready() {
                            self.history = load_history(&self.history_dir);
                            self.history_idx =
                                self.history.iter().position(|p| p == &ready.path);
                            self.load_puzzle_path(&ready.path);

                            if ready.is_mystery {
                                self.current_mystery_prompt = Some(ready.prompt);
                                self.mystery_revealed = false;
                            } else {
                                self.current_mystery_prompt = None;
                                self.mystery_revealed = false;
                            }

                            // Immediately pre-generate the next puzzle in advance!
                            match self.mode {
                                AppMode::Mystery => {
                                    self.queue_next_mystery();
                                }
                                AppMode::Custom => {
                                    if self.is_custom_prompt_locked() {
                                        if let Some(locked) = self.locked_prompt.clone() {
                                            self.generator.request(&locked, true, false);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });

                // Row 3: Status bar
                ui.add_space(4.0);
                let hist_label = match self.history_idx {
                    Some(i) if !self.history.is_empty() => {
                        format!("History: {}/{}", i + 1, self.history.len())
                    }
                    _ => "History: 0".to_string(),
                };
                let status_text = format!("{}   |   {}", self.generator.get_status(), hist_label);
                ui.add(
                    egui::Label::new(egui::RichText::new(&status_text).color(MUTED).size(13.0))
                        .truncate(),
                )
                .on_hover_text(status_text);
            });

        // --- Dynamically Scaled Square Puzzle Board ---
        egui::CentralPanel::default()
            .frame(egui::Frame::NONE.fill(BG_PANEL))
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = Vec2::ZERO;

                let avail = ui.available_size();
                let side = avail.x.min(avail.y).max(64.0);
                let (outer_rect, _) = ui.allocate_exact_size(avail, Sense::hover());
                let board_rect =
                    egui::Rect::from_center_size(outer_rect.center(), Vec2::splat(side));
                let response = ui.interact(board_rect, ui.id().with("puzzle_board"), Sense::click());

                if let Some(tex) = &self.board_texture {
                    ui.painter().image(
                        tex.id(),
                        board_rect,
                        egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
                        Color32::WHITE,
                    );
                }

                if response.clicked() {
                    if let Some(pos) = response.interact_pointer_pos() {
                        let norm_x = ((pos.x - board_rect.min.x) / board_rect.width())
                            .clamp(0.0, 0.9999);
                        let norm_y = ((pos.y - board_rect.min.y) / board_rect.height())
                            .clamp(0.0, 0.9999);
                        let gx = (norm_x * GRID_SIZE as f32) as usize;
                        let gy = (norm_y * GRID_SIZE as f32) as usize;
                        if self.puzzle.move_tile(gx, gy) {
                            self.board_dirty = true;
                        }
                    }
                }
            });
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.generator.shutdown();
    }
}

fn main() -> eframe::Result<()> {
    let threads = generator::default_cpu_threads();
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([WINDOW_WIDTH, WINDOW_HEIGHT])
            .with_min_inner_size([MIN_WINDOW_WIDTH, MIN_WINDOW_HEIGHT])
            .with_resizable(true)
            .with_title("AI Sliding Puzzle (Unified-LDM)"),
        ..Default::default()
    };

    eframe::run_native(
        "AI Sliding Puzzle (Unified-LDM)",
        options,
        Box::new(|cc| Ok(Box::new(GenSlideApp::new(cc)))),
    )
}
