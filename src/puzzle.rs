use std::path::Path;

use image::imageops::FilterType;
use image::RgbImage;
use rand::seq::SliceRandom;

pub const BOARD_SIZE: usize = 512;
pub const GRID_SIZE: usize = 4;
pub const TILE_SIZE: usize = BOARD_SIZE / GRID_SIZE;
pub const SHUFFLE_MOVES: usize = GRID_SIZE * GRID_SIZE * 10;

pub struct Puzzle {
    /// Flattened `GRID_SIZE * GRID_SIZE` grid; `0` represents the empty slot,
    /// `1..=15` represent tiles 0..15, and `16` represents the completed corner tile.
    board: [u8; GRID_SIZE * GRID_SIZE],
    empty_x: usize,
    empty_y: usize,
    solved_shown: bool,
    source_image: RgbImage,
}

impl Puzzle {
    pub fn from_path(path: Option<&Path>) -> Self {
        let img = path.and_then(|p| {
            if p.exists() {
                image::open(p).ok().map(|im| im.to_rgb8())
            } else {
                None
            }
        });
        Self::from_image(img)
    }

    pub fn from_image(img: Option<RgbImage>) -> Self {
        let resized = match img {
            Some(src) => {
                if src.width() == BOARD_SIZE as u32 && src.height() == BOARD_SIZE as u32 {
                    src
                } else {
                    image::imageops::resize(
                        &src,
                        BOARD_SIZE as u32,
                        BOARD_SIZE as u32,
                        FilterType::Lanczos3,
                    )
                }
            }
            None => placeholder_image(),
        };

        let mut puzzle = Self {
            board: [0; GRID_SIZE * GRID_SIZE],
            empty_x: GRID_SIZE - 1,
            empty_y: GRID_SIZE - 1,
            solved_shown: false,
            source_image: resized,
        };
        puzzle.reset();
        puzzle.shuffle();
        puzzle
    }

    pub fn reset(&mut self) {
        for i in 0..(GRID_SIZE * GRID_SIZE - 1) {
            self.board[i] = (i + 1) as u8;
        }
        self.board[GRID_SIZE * GRID_SIZE - 1] = 0;
        self.empty_x = GRID_SIZE - 1;
        self.empty_y = GRID_SIZE - 1;
        self.solved_shown = false;
    }

    pub fn shuffle(&mut self) {
        let mut rng = rand::thread_rng();
        let mut last_empty = (self.empty_x, self.empty_y);
        for _ in 0..SHUFFLE_MOVES {
            let mut candidates = Vec::with_capacity(4);
            let dirs: [(isize, isize); 4] = [(0, 1), (1, 0), (0, -1), (-1, 0)];
            for (dx, dy) in dirs {
                let nx = self.empty_x as isize + dx;
                let ny = self.empty_y as isize + dy;
                if nx >= 0 && nx < GRID_SIZE as isize && ny >= 0 && ny < GRID_SIZE as isize {
                    let pos = (nx as usize, ny as usize);
                    if pos != last_empty {
                        candidates.push(pos);
                    }
                }
            }
            if let Some(&(nx, ny)) = candidates.choose(&mut rng) {
                last_empty = (self.empty_x, self.empty_y);
                self.move_tile(nx, ny);
            }
        }
    }

    pub fn move_tile(&mut self, x: usize, y: usize) -> bool {
        if self.solved_shown || x >= GRID_SIZE || y >= GRID_SIZE {
            return false;
        }
        let dist = x.abs_diff(self.empty_x) + y.abs_diff(self.empty_y);
        if dist != 1 {
            return false;
        }
        let clicked_idx = y * GRID_SIZE + x;
        let empty_idx = self.empty_y * GRID_SIZE + self.empty_x;
        self.board.swap(clicked_idx, empty_idx);
        self.empty_x = x;
        self.empty_y = y;
        true
    }

    /// Slide the tile adjacent to the empty slot in the given direction into the empty slot.
    pub fn slide_direction(&mut self, dx: isize, dy: isize) -> bool {
        if self.solved_shown {
            return false;
        }
        let tx = self.empty_x as isize - dx;
        let ty = self.empty_y as isize - dy;
        if tx >= 0 && tx < GRID_SIZE as isize && ty >= 0 && ty < GRID_SIZE as isize {
            self.move_tile(tx as usize, ty as usize)
        } else {
            false
        }
    }

    pub fn is_solved(&self) -> bool {
        if self.solved_shown {
            return false;
        }
        (0..(GRID_SIZE * GRID_SIZE - 1)).all(|i| self.board[i] == (i + 1) as u8)
            && self.board[GRID_SIZE * GRID_SIZE - 1] == 0
    }

    pub fn complete_image(&mut self) {
        self.board[GRID_SIZE * GRID_SIZE - 1] = (GRID_SIZE * GRID_SIZE) as u8;
        self.solved_shown = true;
    }

    /// Render the current 512x512 puzzle board to an RGBA byte buffer for egui texture upload.
    pub fn render_rgba(&self) -> Vec<u8> {
        let mut rgba = vec![255u8; BOARD_SIZE * BOARD_SIZE * 4];
        let src_raw = self.source_image.as_raw();

        for gy in 0..GRID_SIZE {
            for gx in 0..GRID_SIZE {
                let val = self.board[gy * GRID_SIZE + gx];
                if val == 0 {
                    // White empty tile (already 255)
                    continue;
                }
                let src_idx = (val - 1) as usize;
                let src_gx = src_idx % GRID_SIZE;
                let src_gy = src_idx / GRID_SIZE;

                for py in 0..TILE_SIZE {
                    let sy = src_gy * TILE_SIZE + py;
                    let dy = gy * TILE_SIZE + py;
                    let src_row = (sy * BOARD_SIZE + src_gx * TILE_SIZE) * 3;
                    let dst_row = (dy * BOARD_SIZE + gx * TILE_SIZE) * 4;
                    for px in 0..TILE_SIZE {
                        let s = src_row + px * 3;
                        let d = dst_row + px * 4;
                        rgba[d] = src_raw[s];
                        rgba[d + 1] = src_raw[s + 1];
                        rgba[d + 2] = src_raw[s + 2];
                        rgba[d + 3] = 255;
                    }
                }
            }
        }

        if !self.solved_shown {
            // Draw crisp 1px dark grid lines between tiles
            for i in 1..GRID_SIZE {
                let line = i * TILE_SIZE;
                for p in 0..BOARD_SIZE {
                    // Vertical line
                    let v = (p * BOARD_SIZE + line) * 4;
                    rgba[v] = 20;
                    rgba[v + 1] = 20;
                    rgba[v + 2] = 24;
                    // Horizontal line
                    let h = (line * BOARD_SIZE + p) * 4;
                    rgba[h] = 20;
                    rgba[h + 1] = 20;
                    rgba[h + 2] = 24;
                }
            }
        }

        rgba
    }
}

fn placeholder_image() -> RgbImage {
    let mut img = RgbImage::new(BOARD_SIZE as u32, BOARD_SIZE as u32);
    for (x, y, px) in img.enumerate_pixels_mut() {
        let r = 48 + ((x * 28) / BOARD_SIZE as u32) as u8;
        let g = 78 + ((y * 36) / BOARD_SIZE as u32) as u8;
        let b = 122 + (((x + y) * 24) / (2 * BOARD_SIZE as u32)) as u8;
        *px = image::Rgb([r, g, b]);
    }
    img
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_and_solve_flow() {
        let mut p = Puzzle::from_image(None);
        p.reset();
        assert!(p.is_solved());

        // Move tile left of empty slot into empty slot
        assert!(p.move_tile(2, 3));
        assert!(!p.is_solved());

        // Non-adjacent tile should be rejected
        assert!(!p.move_tile(0, 0));

        // Move it back -> solved again
        assert!(p.move_tile(3, 3));
        assert!(p.is_solved());

        // Complete image locks movement
        p.complete_image();
        assert!(!p.move_tile(2, 3));
    }

    #[test]
    fn render_rgba_matches_board_size() {
        let p = Puzzle::from_image(None);
        let rgba = p.render_rgba();
        assert_eq!(rgba.len(), BOARD_SIZE * BOARD_SIZE * 4);
    }
}
