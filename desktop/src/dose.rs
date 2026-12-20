//! A plan's dose, on its own grid, and the Gy at a point.

use anyhow::{Result, ensure};

use crate::volume::Geometry;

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
}
