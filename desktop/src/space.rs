//! Where a voxel sits in the patient, and back.
//!
//! The same frame the service uses (nifti.volume_to_sitk): columns run along
//! the first orientation vector, rows along the second, slices along their
//! cross product, starting at the origin.

use crate::volume::Geometry;

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

impl Geometry {
    fn axes(&self) -> [[f64; 3]; 3] {
        let o = self.orientation;
        let (column, row) = ([o[0], o[1], o[2]], [o[3], o[4], o[5]]);
        [cross(column, row), row, column]
    }

    /// Stored (slice, row, column) to patient mm.
    pub fn to_patient(&self, voxel: [f64; 3]) -> [f64; 3] {
        let axes = self.axes();
        std::array::from_fn(|k| self.origin[k] + (0..3).map(|i| voxel[i] * self.spacing[i] * axes[i][k]).sum::<f64>())
    }

    /// Patient mm to stored (slice, row, column), not rounded.
    pub fn to_voxel(&self, point: [f64; 3]) -> [f64; 3] {
        let offset: [f64; 3] = std::array::from_fn(|k| point[k] - self.origin[k]);
        let axes = self.axes();
        std::array::from_fn(|i| dot(offset, axes[i]) / self.spacing[i])
    }

    /// Stored (row, column) to where it is drawn, and back: the same flip.
    pub fn flip(&self, row: f64, column: f64) -> (f64, f64) {
        let [_, rows, columns] = self.shape;
        if self.orientation[0] < 0.0 { (rows as f64 - 1.0 - row, columns as f64 - 1.0 - column) } else { (row, column) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(orientation: [f64; 6]) -> Geometry {
        Geometry { shape: [10, 20, 30], spacing: [2.0, 1.5, 0.5], origin: [10.0, 20.0, 30.0], orientation }
    }

    #[test]
    fn upright_steps_along_the_axes() {
        let g = geometry([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
        // slice 1, row 2, column 3
        assert_eq!(g.to_patient([1.0, 2.0, 3.0]), [10.0 + 1.5, 20.0 + 3.0, 30.0 + 2.0]);
    }

    #[test]
    fn rotated_steps_backwards() {
        let g = geometry([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]);
        assert_eq!(g.to_patient([1.0, 2.0, 3.0]), [10.0 - 1.5, 20.0 - 3.0, 30.0 + 2.0]);
    }

    #[test]
    fn there_and_back() {
        // slightly tilted, like TL-s0012
        let g = geometry([0.9995, -0.0179, 0.0254, 0.0180, 0.9998, 0.0004]);
        let n = (0.9995f64.powi(2) + 0.0179f64.powi(2) + 0.0254f64.powi(2)).sqrt();
        let m = (0.0180f64.powi(2) + 0.9998f64.powi(2) + 0.0004f64.powi(2)).sqrt();
        let g = Geometry {
            orientation: [0.9995 / n, -0.0179 / n, 0.0254 / n, 0.0180 / m, 0.9998 / m, 0.0004 / m],
            ..g
        };
        let back = g.to_voxel(g.to_patient([4.0, 7.5, 12.25]));
        for (a, b) in back.iter().zip([4.0, 7.5, 12.25]) {
            assert!((a - b).abs() < 0.01, "{back:?}");
        }
    }

    #[test]
    fn flip_matches_render() {
        let g = geometry([-1.0, 0.0, 0.0, 0.0, -1.0, 0.0]);
        assert_eq!(g.flip(0.0, 0.0), (19.0, 29.0));
        assert_eq!(g.flip(19.0, 29.0), (0.0, 0.0));
        assert_eq!(geometry([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]).flip(3.0, 4.0), (3.0, 4.0));
    }
}
