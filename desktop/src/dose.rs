//! A plan's dose, on its own grid, and the Gy at a point.

use anyhow::{Result, ensure};

use crate::volume::Geometry;

/// Percent of the prescribed dose, and the line's colour.
pub const LEVELS: [(f32, [u8; 3]); 4] = [
    (95.0, [0xff, 0x4d, 0x4d]),
    (80.0, [0xff, 0xa5, 0x00]),
    (50.0, [0x00, 0xff, 0x00]),
    (30.0, [0x8b, 0x00, 0xff]),
];

#[derive(Debug, Clone)]
pub struct Dose {
    pub geometry: Geometry,
    /// Gy, stored as (slices, rows, columns)
    pub gy: Vec<f32>,
}

impl Dose {
    pub fn from_bytes(geometry: Geometry, bytes: &[u8]) -> Result<Self> {
        let [slices, rows, columns] = geometry.shape;
        let voxels = slices * rows * columns;
        ensure!(slices > 1 && rows > 0 && columns > 0, "the dose grid is empty or flat");
        ensure!(bytes.len() == voxels * 4, "expected {} bytes of dose, got {}", voxels * 4, bytes.len());
        ensure!(geometry.spacing.iter().all(|s| s.is_finite() && *s > 0.0), "the dose grid has no size");
        let gy = bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
        Ok(Self { geometry, gy })
    }

    /// The dose at a patient point, blended from the eight stored around it.
    /// None outside the grid: the plan says nothing there, which isn't 0 Gy.
    pub fn at(&self, point: [f64; 3]) -> Option<f32> {
        let [slices, rows, columns] = self.geometry.shape;
        let v = self.geometry.to_voxel(point);
        let inside = v.iter().zip([slices, rows, columns]).all(|(p, n)| *p >= 0.0 && *p <= (n - 1) as f64);
        if !inside {
            return None;
        }

        // the corner below, and how far past it, along each axis
        let low: [usize; 3] = std::array::from_fn(|i| v[i].floor() as usize);
        let t: [f64; 3] = std::array::from_fn(|i| v[i] - low[i] as f64);
        let high: [usize; 3] = std::array::from_fn(|i| (low[i] + 1).min([slices, rows, columns][i] - 1));

        let mut gy = 0.0;
        for corner in 0..8 {
            let pick = |i: usize| corner >> i & 1 == 1;
            let index: [usize; 3] = std::array::from_fn(|i| if pick(i) { high[i] } else { low[i] });
            let weight: f64 = (0..3).map(|i| if pick(i) { t[i] } else { 1.0 - t[i] }).product();
            gy += weight * f64::from(self.gy[(index[0] * rows + index[1]) * columns + index[2]]);
        }
        Some(gy as f32)
    }

    /// the highest dose in the grid
    pub fn highest(&self) -> f32 {
        self.gy.iter().copied().fold(0.0, f32::max)
    }

    /// dose values at every px of a ct slice
    pub fn on_slice(&self, ct: &Geometry, slice: usize) -> Vec<Option<f32>> {
        let [_, rows, columns] = ct.shape;
        let mut plane = Vec::with_capacity(rows * columns);

        for row in 0..rows {
            for column in 0..columns {
                let point = ct.to_patient([
                    slice as f64,
                    row as f64,
                    column as f64,
                ]);

                plane.push(self.at(point));
            }
        }

        plane
    }
}

/// Find dose contour pixels at the specified dose threshold.
pub fn line(
    plane: &[Option<f32>],
    columns: usize,
    gy: f32,
) -> Vec<[usize; 2]> {
    if columns == 0 {
        return Vec::new();
    }

    let rows = plane.len() / columns;
    let mut result = Vec::new();

    for row in 0..rows {
        for column in 0..columns {
            let index = row * columns + column;

            if !plane[index].is_some_and(|dose| dose >= gy) {
                continue;
            }

            let neighbours = [
                (row.checked_sub(1), Some(column)),
                (
                    if row + 1 < rows {
                        Some(row + 1)
                    } else {
                        None
                    },
                    Some(column),
                ),
                (Some(row), column.checked_sub(1)),
                (
                    Some(row),
                    if column + 1 < columns {
                        Some(column + 1)
                    } else {
                        None
                    },
                ),
            ];

            let edge = neighbours.iter().any(|&(r, c)| {
                match (r, c) {
                    (Some(r), Some(c)) => plane[r * columns + c]
                        .is_some_and(|dose| dose < gy),
                    _ => false,
                }
            });

            if edge {
                result.push([row, column]);
            }
        }
    }

    result
}

/// Parse the prescribed dose from the input box
pub fn prescribed(text: &str) -> Option<f32> {
    let value = text.trim().replace(',', ".");
    let gy: f32 = value.parse().ok()?;

    (gy > 0.0 && gy <= 200.0).then_some(gy)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dose(orientation: [f64; 6]) -> Dose {
        let geometry = Geometry { shape: [2, 2, 2], spacing: [2.0, 2.0, 2.0], origin: [0.0, 0.0, 0.0], orientation };
        Dose { geometry, gy: vec![0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0] }
    }

    fn upright() -> Dose {
        dose([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])
    }

    #[test]
    fn the_stored_number_at_a_grid_point() {
        assert_eq!(upright().at([0.0, 0.0, 0.0]), Some(0.0));
        // x is the column, y the row, z the slice
        assert_eq!(upright().at([2.0, 0.0, 0.0]), Some(2.0));
        assert_eq!(upright().at([0.0, 2.0, 0.0]), Some(4.0));
        assert_eq!(upright().at([0.0, 0.0, 2.0]), Some(8.0));
        assert_eq!(upright().at([2.0, 2.0, 2.0]), Some(14.0));
    }

    #[test]
    fn the_average_halfway() {
        assert_eq!(upright().at([1.0, 0.0, 0.0]), Some(1.0));
        assert_eq!(upright().at([1.0, 1.0, 1.0]), Some(7.0));
    }

    #[test]
    fn nothing_just_outside() {
        assert_eq!(upright().at([2.01, 0.0, 0.0]), None);
        assert_eq!(upright().at([0.0, -0.01, 0.0]), None);
        assert_eq!(upright().at([0.0, 0.0, 2.01]), None);
    }

    #[test]
    fn a_turned_scan_runs_the_other_way() {
        // columns run to the patient's right, rows to the back
        let turned = dose([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]);
        assert_eq!(turned.at([-2.0, 0.0, 0.0]), Some(2.0));
        assert_eq!(turned.at([0.0, -2.0, 2.0]), Some(12.0));
        assert_eq!(turned.at([2.0, 0.0, 0.0]), None);
    }

    #[test]
    fn bytes_must_fill_the_grid() {
        let g = upright().geometry;
        let bytes: Vec<u8> = (0..8).flat_map(|i| (i as f32).to_le_bytes()).collect();
        assert_eq!(Dose::from_bytes(g.clone(), &bytes).unwrap().gy[7], 7.0);
        assert!(Dose::from_bytes(g, &bytes[4..]).is_err());
    }

    #[test]
    fn the_highest_dose() {
        assert_eq!(upright().highest(), 14.0);
    }

    #[test]
    fn a_ct_slice_gets_the_dose_at_its_own_pixels() {
        // finer than the dose, and one column wider
        let ct = Geometry { shape: [2, 3, 4], spacing: [2.0, 1.0, 1.0], ..upright().geometry };
        let some = |gy: [f32; 3]| [Some(gy[0]), Some(gy[1]), Some(gy[2]), None];
        assert_eq!(upright().on_slice(&ct, 0), [some([0.0, 1.0, 2.0]), some([2.0, 3.0, 4.0]), some([4.0, 5.0, 6.0])].concat());
        assert_eq!(upright().on_slice(&ct, 1), [some([8.0, 9.0, 10.0]), some([10.0, 11.0, 12.0]), some([12.0, 13.0, 14.0])].concat());
    }

    #[test]
    fn the_line_is_where_the_dose_falls_below() {
        let rising = [Some(0.0), Some(1.0), Some(2.0), Some(3.0), Some(4.0)].repeat(3);
        assert_eq!(line(&rising, 5, 2.0), [[0usize, 2], [1, 2], [2, 2]]);
        // all of it above, or none of it
        assert!(line(&rising, 5, 0.0).is_empty());
        assert!(line(&rising, 5, 4.1).is_empty());
    }

    #[test]
    fn no_line_along_the_end_of_the_grid() {
        let cut = [None, None, Some(2.0), Some(3.0), Some(4.0)].repeat(3);
        assert!(line(&cut, 5, 2.0).is_empty());
    }

    #[test]
    fn a_line_goes_all_the_way_round() {
        // a 3 x 3 square of 10 gy in the middle of a 5 x 5 slice
        let square: Vec<_> = (0..25).map(|i| Some(if (1..4).contains(&(i / 5)) && (1..4).contains(&(i % 5)) { 10.0 } else { 0.0 })).collect();
        let round = line(&square, 5, 5.0);
        assert_eq!(round.len(), 8);
        assert!(!round.contains(&[2, 2]));
    }

    #[test]
    fn the_prescribed_dose_as_typed() {
        for text in ["57", "57.0", " 57,0 "] {
            assert_eq!(prescribed(text), Some(57.0));
        }
        for text in ["", "0", "-5", "inf", "nan", "500", "57 Gy"] {
            assert_eq!(prescribed(text), None);
        }
    }
}
