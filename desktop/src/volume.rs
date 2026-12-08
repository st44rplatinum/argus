//! A CT volume in memory, and one slice of it as grey pixels.

use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Debug, Clone, Deserialize)]
pub struct Geometry {
    /// slices, rows, columns
    pub shape: [usize; 3],
    /// mm, same order
    #[allow(dead_code)] // for the next step
    pub spacing: [f64; 3],
    /// patient position of the first voxel
    #[allow(dead_code)]
    pub origin: [f64; 3],
    /// direction of a row, then of a column
    pub orientation: [f64; 6],
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Window {
    pub center: f32,
    pub width: f32,
}

impl Window {
    pub const SOFT_TISSUE: Window = Window {
        center: 40.0,
        width: 300.0,
    };

    /// 0 at the bottom of the window, 255 at the top.
    pub fn grey(self, hu: i16) -> u8 {
        let low = self.center - self.width / 2.0;
        let high = self.center + self.width / 2.0;
        ((f32::from(hu) - low) / (high - low) * 255.0)
            .round()
            .clamp(0.0, 255.0) as u8
    }
}

pub struct Volume {
    pub geometry: Geometry,
    hu: Vec<i16>,
}

impl Volume {
    pub fn from_bytes(geometry: Geometry, bytes: &[u8]) -> Result<Self> {
        let voxels = geometry.shape[0] * geometry.shape[1] * geometry.shape[2];
        ensure!(voxels > 0, "volume has no voxels");
        ensure!(
            bytes.len() == voxels * 2,
            "expected {} bytes for {:?}, got {}",
            voxels * 2,
            geometry.shape,
            bytes.len()
        );

        let row = geometry.orientation[0];
        let column = geometry.orientation[4];
        ensure!(
            row.abs() > 0.9 && column.abs() > 0.9,
            "only axial scans can be shown"
        );
        ensure!(
            (row < 0.0) == (column < 0.0),
            "mirrored scans cannot be shown"
        );

        let hu = bytes
            .chunks_exact(2)
            .map(|pair| i16::from_le_bytes([pair[0], pair[1]]))
            .collect();
        Ok(Self { geometry, hu })
    }

    pub fn slices(&self) -> usize {
        self.geometry.shape[0]
    }

    /// Hounsfield units at a stored (slice, row, column).
    pub fn hu(&self, slice: usize, row: usize, column: usize) -> Option<i16> {
        let [slices, rows, columns] = self.geometry.shape;
        (slice < slices && row < rows && column < columns).then(|| self.hu[(slice * rows + row) * columns + column])
    }

    /// One slice as RGBA, patient's right on the left and front at the top.
    pub fn render(&self, slice: usize, window: Window) -> Vec<u8> {
        let [_, rows, columns] = self.geometry.shape;
        let start = slice * rows * columns;
        let flipped = self.geometry.orientation[0] < 0.0;
        let mut pixels = Vec::with_capacity(rows * columns * 4);

        for row in 0..rows {
            let stored_row = if flipped { rows - 1 - row } else { row };
            for column in 0..columns {
                let stored_column = if flipped {
                    columns - 1 - column
                } else {
                    column
                };
                let grey = window.grey(self.hu[start + stored_row * columns + stored_column]);
                pixels.extend_from_slice(&[grey, grey, grey, 255]);
            }
        }

        pixels
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(orientation: [f64; 6]) -> Geometry {
        Geometry {
            shape: [2, 2, 3],
            spacing: [1.5; 3],
            origin: [0.0; 3],
            orientation,
        }
    }

    const UPRIGHT: [f64; 6] = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0];
    const ROTATED: [f64; 6] = [-1.0, 0.0, 0.0, 0.0, -1.0, 0.0];

    /// slice 1 holds 0, 50, 100 / 150, 200, 250
    fn volume(orientation: [f64; 6]) -> Volume {
        let hu: Vec<i16> = vec![-1000; 6]
            .into_iter()
            .chain((0..6).map(|i| i * 50))
            .collect();
        let bytes: Vec<u8> = hu.iter().flat_map(|v| v.to_le_bytes()).collect();
        Volume::from_bytes(geometry(orientation), &bytes).unwrap()
    }

    fn greys(v: &Volume, slice: usize) -> Vec<u8> {
        v.render(
            slice,
            Window {
                center: 127.5,
                width: 255.0,
            },
        )
        .chunks(4)
        .map(|p| p[0])
        .collect()
    }

    #[test]
    fn window_edges() {
        let w = Window {
            center: 40.0,
            width: 300.0,
        };
        assert_eq!(w.grey(-110), 0);
        assert_eq!(w.grey(40), 128);
        assert_eq!(w.grey(190), 255);
        assert_eq!(w.grey(-1024), 0);
        assert_eq!(w.grey(3000), 255);
    }

    #[test]
    fn right_slice_and_order() {
        assert_eq!(greys(&volume(UPRIGHT), 0), [0; 6]);
        assert_eq!(greys(&volume(UPRIGHT), 1), [0, 50, 100, 150, 200, 250]);
    }

    #[test]
    fn rotated_scan_is_turned_upright() {
        assert_eq!(greys(&volume(ROTATED), 1), [250, 200, 150, 100, 50, 0]);
    }

    #[test]
    fn pixels_are_opaque() {
        assert!(
            volume(UPRIGHT)
                .render(1, Window::SOFT_TISSUE)
                .chunks(4)
                .all(|p| p[3] == 255)
        );
    }

    #[test]
    fn wrong_size_is_refused() {
        assert!(Volume::from_bytes(geometry(UPRIGHT), &[0; 23]).is_err());
    }

    #[test]
    fn mirrored_is_refused() {
        assert!(Volume::from_bytes(geometry([-1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), &[0; 24]).is_err());
    }

    #[test]
    fn coronal_is_refused() {
        assert!(Volume::from_bytes(geometry([1.0, 0.0, 0.0, 0.0, 0.0, -1.0]), &[0; 24]).is_err());
    }
}
