use super::*;

#[test]
fn space_map_saves_values_and_membership_without_filling_holes() {
    let output = run_case_clif_jit(
        r#"
+++ toml
locale = "en"
+++ faber
space Grid {
    axis size x ∈ [2, 4, 8]
    axis size y ∈ [1, 3, 4]
    without x ≡ 4 and y ≡ 3
}
space Empty = Grid ∖ Grid
space Zero { axis size x ∈ [0] }
main {
    let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> result ← map from Grid at [i, j] let p → signed {
        return p.x * p.x * p.y
    }
    assert result.values[[0, 0]] ≡ 4
    assert result.values[[1, 1]] ≡ 0
    assert result.values[[1, 2]] ≡ 64
    assert result.values[[2, 2]] ≡ 256
    assert result.valid[[0, 0]] ≡ true
    assert result.valid[[1, 1]] ≡ false
    assert result.valid[[1, 2]] ≡ true
    let signed sum ← reduce via sum from Grid at [i, j] let p {
        return result.values[[i, j]]
    }
    let signed minimum ← (reduce via min from Grid at [i, j] let p {
        return result.values[[i, j]]
    }) coalesce 0
    let signed direct ← reduce via sum from Grid let p {
        return p.x * p.x * p.y
    }
    assert sum ≡ 624
    assert minimum ≡ 4
    assert sum ≡ direct
    let _ after ← Grid[4]
    let list<signed, [2]> positions ← Grid.indices(after)
    assert positions[0] ≡ 1
    assert positions[1] ≡ 2
    assert result.values[[positions[0], positions[1]]] ≡ 64
    let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> empty ← map from Empty at [i, j] let p → signed {
        return p.x
    }
    assert empty.values[[1, 2]] ≡ 0
    assert empty.valid[[1, 2]] ≡ false
    let record<values: tensor<signed, [1]>, valid: tensor<bool, [1]>> zero ← map from Zero at [i] let p → signed {
        return p.x
    }
    assert zero.values[[0]] ≡ 0
    assert zero.valid[[0]] ≡ true
    let list<signed> one ← [7]
    let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> guarded ← map from Grid at [i, j] let p → signed {
        return one[when p.x ≡ 4 and p.y ≡ 3 then 1 else 0]
    }
    assert guarded.values[[1, 2]] ≡ 7
}
"#,
        "en",
    );
    assert!(output.is_empty());
}
