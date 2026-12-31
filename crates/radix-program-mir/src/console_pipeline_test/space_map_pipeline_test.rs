use super::*;

#[test]
fn space_map_saves_values_and_membership_without_filling_holes() {
    let output = run_case_clif_jit(
        r#"+++ toml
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
    let signed minimum ← reduce via min from Grid at [i, j] let p {
        return result.values[[i, j]]
    }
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

#[test]
fn masked_field_observation_bridge_roundtrips_and_rejects_bad_masks_on_clif() {
    let output = run_case_clif_jit(
        r#"+++ toml
locale = "en"
+++ faber
space Grid {
    axis size x ∈ [2, 4, 8]
    axis size y ∈ [1, 3, 4]
    without x ≡ 4 and y ≡ 3
}
space Empty = Grid ∖ Grid
space Zero { axis size x ∈ [0] }
space Worker { axis unsigned id ∈ [10, 20, 30] }
space Senior = Worker { without id ≡ 20 }
fn recv(field<Grid, signed, via masked> op, mut list<signed> trace) → field<Grid, signed, via masked> {
    trace.push(1)
    return op
}
fn recv_mut(mut field<Grid, signed, via masked> op, mut list<signed> trace) → mut field<Grid, signed, via masked> {
    trace.push(1)
    return op
}
fn key_fn(point<Grid> p, mut list<signed> trace) → point<Grid> {
    trace.push(2)
    return p
}
fn rhs_fn(signed v, mut list<signed> trace) → signed {
    trace.push(3)
    return v
}
main {
    # Existing 3x3 observation case with real zero at (2, 1) -> [0, 0]
    # and guarded hole at (4, 3) -> [1, 1] (never runs body).
    let list<signed> guard ← [7]
    let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> obs ← map from Grid at [i, j] let p → signed {
        let signed _ ← guard[when p.x ≡ 4 and p.y ≡ 3 then 1 else 0]
        if p.x ≡ 2 and p.y ≡ 1 then return 0
        return p.x * p.x * p.y
    }
    assert obs.values[[0, 0]] ≡ 0
    assert obs.valid[[0, 0]] ≡ true
    assert obs.values[[1, 1]] ≡ 0
    assert obs.valid[[1, 1]] ≡ false
    assert obs.values[[1, 2]] ≡ 64
    assert obs.valid[[1, 2]] ≡ true

    # Round-trip obs -> field<Grid, signed, via masked> -> obs and compare against compact field.
    let list<signed> compact_values ← [0, 12, 16, 16, 64, 64, 192, 256]
    let tensor<signed, [8]> compact_buf ← compact_values ↦ tensor<signed, [8]>
    mut bool roundtrip_ok ← false
    do {
        mut field<Grid, signed, via masked> mf ← obs ↦ field<Grid, signed, via masked>
        let field<Grid, signed> cf ← compact_buf ↦ field<Grid, signed>
        for exclusive 8 let k {
            let point<Grid> p ← Grid[k]
            assert mf[p] ≡ cf[p]
            assert mf[p] ≡ compact_values[k]
        }
        # Admitted real zero is distinct from excluded hole.
        let point<Grid> p_zero ← Grid[0]
        assert mf[p_zero] ≡ 0
        # Write through masked field in place without disturbing valid mask.
        let point<Grid> p4 ← Grid[4]
        assert mf[p4] ≡ 64
        mf[p4] ← 99
        let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> back ← mf ↦ record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>>
        assert back.values[[0, 0]] ≡ 0
        assert back.valid[[0, 0]] ≡ true
        assert back.values[[1, 1]] ≡ 0
        assert back.valid[[1, 1]] ≡ false
        assert back.values[[1, 2]] ≡ 99
        assert back.valid[[1, 2]] ≡ true
        # Receiver before key before RHS evaluation order.
        mut list<signed> trace ← []
        let signed _ ← recv(mf, mut trace)[key_fn(p4, mut trace)]
        assert trace.length() ≡ 2 and trace[0] ≡ 1 and trace[1] ≡ 2
        trace ← []
        recv_mut(mut mf, mut trace)[key_fn(p4, mut trace)] ← rhs_fn(64, mut trace)
        assert trace.length() ≡ 3 and trace[0] ≡ 1 and trace[1] ≡ 2 and trace[2] ≡ 3
        assert mf[p4] ≡ 64
        roundtrip_ok ← true
    } catch err {
        assert false
    }
    assert roundtrip_ok

    # Reject incompatible mask (hole marked valid) via catch.
    mut bool rejected_bad_mask ← false
    mut record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> bad_obs ← map from Grid at [i, j] let p → signed {
        return p.x * p.x * p.y
    }
    bad_obs.valid[[1, 1]] ← true
    do {
        let field<Grid, signed, via masked> _ ← bad_obs ↦ field<Grid, signed, via masked>
    } catch err {
        rejected_bad_mask ← true
    }
    assert rejected_bad_mask

    # Reject incompatible mask (admitted member marked invalid) via catch.
    mut bool rejected_missing_member ← false
    mut record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> missing_obs ← map from Grid at [i, j] let p → signed {
        return p.x * p.x * p.y
    }
    missing_obs.valid[[0, 0]] ← false
    do {
        let field<Grid, signed, via masked> _ ← missing_obs ↦ field<Grid, signed, via masked>
    } catch err {
        rejected_missing_member ← true
    }
    assert rejected_missing_member

    # Subset key Senior ⊆ Worker reads parent source position [2], not local [1].
    let record<values: tensor<signed, [3]>, valid: tensor<bool, [3]>> worker_obs ← map from Worker at [i] let p → signed {
        return p.id ↦ signed
    }
    do {
        let field<Worker, signed, via masked> wf ← worker_obs ↦ field<Worker, signed, via masked>
        let point<Senior> s ← Senior[1]
        assert s.id ≡ 30
        assert s.ordinal() ≡ 1
        assert wf[s] ≡ 30
    } catch err {
        assert false
    }

    # Filtered-empty domain (shape [3, 3], all valid = false) round-trips cleanly.
    let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> empty_obs ← map from Empty at [i, j] let p → signed {
        return p.x
    }
    do {
        let field<Empty, signed, via masked> ef ← empty_obs ↦ field<Empty, signed, via masked>
        let record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>> empty_back ← ef ↦ record<values: tensor<signed, [3, 3]>, valid: tensor<bool, [3, 3]>>
        assert empty_back.valid[[1, 1]] ≡ false
    } catch err {
        assert false
    }

    # Single-value zero domain ([0]) preserves valid zero.
    let record<values: tensor<signed, [1]>, valid: tensor<bool, [1]>> zero_obs ← map from Zero at [i] let p → signed {
        return p.x
    }
    do {
        let field<Zero, signed, via masked> zf ← zero_obs ↦ field<Zero, signed, via masked>
        assert zf[Zero[0]] ≡ 0
    } catch err {
        assert false
    }
}
"#,
        "en",
    );
    assert!(output.is_empty());
}
