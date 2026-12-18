//! Cyclic window splitting of `PauliSum` Hamiltonians into window-only,
//! complement-only, and deduplicated crossing channels.

use crate::error::Error;
use crate::mps::ONE;
use crate::mps::charges::Charges;
use crate::mps::mpo::{Local, Mpo};
use crate::observable::PauliSum;
use num_complex::Complex64 as C64;
use std::collections::{BTreeMap, BTreeSet};

/// A crossing term `A_κ^(W) ⊗ B_κ^(opp)` between active window `W` and
/// complement `opp`.
pub(super) enum WindowFactor {
    /// A single operator string on `W` (MPO bond dimension 1 — zero MPO overhead!).
    String(Vec<Local>),
    /// A general mini-MPO on `W`.
    Mpo(Mpo),
}

pub(super) enum OppFactor {
    /// A single operator string on `opp` with scalar factor.
    String(C64, Vec<Local>),
    /// A general mini-MPO on `opp`.
    Mpo(Mpo),
}

pub(in crate::mps::periodic) struct CrossChannel {
    pub(super) win: WindowFactor,
    pub(super) opp: OppFactor,
}

/// A `PauliSum` Hamiltonian split across cyclic window `win_sites` and
/// complement `opp_sites`.
pub(in crate::mps::periodic) struct WindowHamiltonian {
    pub(in crate::mps::periodic) win_sites: Vec<usize>,
    pub(in crate::mps::periodic) opp_sites: Vec<usize>,
    pub(in crate::mps::periodic) shift: f64,
    /// Terms supported purely inside `W` (None if empty).
    pub(in crate::mps::periodic) mpo_w: Option<Mpo>,
    /// Terms supported purely inside `opp` (None if empty).
    pub(in crate::mps::periodic) mpo_opp: Option<Mpo>,
    /// Grouped crossing channels `A_κ^(W) ⊗ B_κ^(opp)`.
    pub(in crate::mps::periodic) cross: Vec<CrossChannel>,
    /// Internal window bond positions `pos ∈ 1..win_sites.len()` strictly
    /// spanned by at least one term in `mpo_w` of span `>= 3` (the only bonds
    /// where 2-site TDVP can ever need global subspace expansion).
    pub(in crate::mps::periodic) gse_bonds: Vec<usize>,
}

type LocalOps = Vec<(usize, Local)>;

/// Split `hamiltonian` onto `win_sites` (`W`, length `L`) and `opp_sites`
/// (`opp`, length `N - L`), validating charge conservation if `charges` is
/// given.
pub(in crate::mps::periodic) fn split_hamiltonian_on_window(
    hamiltonian: &PauliSum,
    win_sites: Vec<usize>,
    opp_sites: Vec<usize>,
    n_qubits: usize,
    charges: Option<&Charges>,
) -> Result<WindowHamiltonian, Error> {
    // Expand to elementary local terms (ladder-split if `charges` is Some,
    // which also validates exact symmetry conservation!).
    let (shift, terms) = Mpo::elementary_terms(hamiltonian, n_qubits, charges)?;

    // Map global qubit index -> (is_in_win, local_index).
    let mut loc = vec![(false, 0usize); n_qubits];
    for (idx, &q) in win_sites.iter().enumerate() {
        loc[q] = (true, idx);
    }
    for (idx, &q) in opp_sites.iter().enumerate() {
        loc[q] = (false, idx);
    }

    let l_win = win_sites.len();
    let l_opp = opp_sites.len();
    let mut w_only: Vec<(C64, LocalOps)> = Vec::new();
    let mut opp_only: Vec<(C64, LocalOps)> = Vec::new();
    let mut raw_cross: Vec<(C64, LocalOps, LocalOps)> = Vec::new();

    for (coeff, ops) in terms {
        let mut w_ops: LocalOps = Vec::new();
        let mut o_ops: LocalOps = Vec::new();
        for (q, op) in ops {
            let (in_w, local_idx) = loc[q];
            if in_w {
                w_ops.push((local_idx, op));
            } else {
                o_ops.push((local_idx, op));
            }
        }
        w_ops.sort_by_key(|&(idx, _)| idx);
        o_ops.sort_by_key(|&(idx, _)| idx);
        match (w_ops.is_empty(), o_ops.is_empty()) {
            (false, true) => w_only.push((coeff, w_ops)),
            (true, false) => opp_only.push((coeff, o_ops)),
            (false, false) => raw_cross.push((coeff, w_ops, o_ops)),
            (true, true) => {}
        }
    }

    // Collect internal bonds strictly spanned by terms of span >= 3 inside W.
    let mut gse_bond_set = BTreeSet::new();
    for (_, w_ops) in &w_only {
        if w_ops.len() >= 2 {
            let first = w_ops[0].0;
            let last = w_ops.last().unwrap().0;
            if last - first >= 2 {
                for pos in (first + 1)..=last {
                    gse_bond_set.insert(pos);
                }
            }
        }
    }
    let gse_bonds: Vec<usize> = gse_bond_set.into_iter().collect();

    // Build remapped Charges for `W` and `opp` if needed for MPO channels.
    let win_charges = charges.map(|ch| remap_charges(ch, &win_sites));
    let opp_charges = charges.map(|ch| remap_charges(ch, &opp_sites));

    let mpo_w = if w_only.is_empty() {
        None
    } else {
        Some(Mpo::from_local_terms(
            &w_only,
            l_win,
            0.0,
            win_charges.as_ref(),
        ))
    };
    let mpo_opp = if opp_only.is_empty() {
        None
    } else {
        Some(Mpo::from_local_terms(
            &opp_only,
            l_opp,
            0.0,
            opp_charges.as_ref(),
        ))
    };

    // Group crossing terms to minimise K:
    // Compare grouping by W-string vs grouping by opp-string and pick fewer groups.
    let mut by_w: BTreeMap<LocalOps, Vec<(C64, LocalOps)>> = BTreeMap::new();
    let mut by_o: BTreeMap<LocalOps, Vec<(C64, LocalOps)>> = BTreeMap::new();
    for (c, w_ops, o_ops) in raw_cross {
        by_w.entry(w_ops.clone())
            .or_default()
            .push((c, o_ops.clone()));
        by_o.entry(o_ops).or_default().push((c, w_ops));
    }

    let mut cross = Vec::new();
    if by_w.len() <= by_o.len() {
        for (w_ops, opp_list) in by_w {
            let mut w_str = vec![Local::I; l_win];
            for (idx, op) in w_ops {
                w_str[idx] = op;
            }
            let opp = if opp_list.len() == 1 {
                let (c, o_ops) = &opp_list[0];
                let mut o_str = vec![Local::I; l_opp];
                for &(idx, op) in o_ops {
                    o_str[idx] = op;
                }
                OppFactor::String(*c, o_str)
            } else {
                let mpo = Mpo::from_local_terms(&opp_list, l_opp, 0.0, opp_charges.as_ref());
                OppFactor::Mpo(mpo)
            };
            cross.push(CrossChannel {
                win: WindowFactor::String(w_str),
                opp,
            });
        }
    } else {
        for (o_ops, win_list) in by_o {
            let mut o_str = vec![Local::I; l_opp];
            for (idx, op) in o_ops {
                o_str[idx] = op;
            }
            let (win, scale) = if win_list.len() == 1 {
                let (c, w_ops) = &win_list[0];
                let mut w_str = vec![Local::I; l_win];
                for &(idx, op) in w_ops {
                    w_str[idx] = op;
                }
                (WindowFactor::String(w_str), *c)
            } else {
                let mpo = Mpo::from_local_terms(&win_list, l_win, 0.0, None);
                (WindowFactor::Mpo(mpo), ONE)
            };
            cross.push(CrossChannel {
                win,
                opp: OppFactor::String(scale, o_str),
            });
        }
    }

    Ok(WindowHamiltonian {
        win_sites,
        opp_sites,
        shift,
        mpo_w,
        mpo_opp,
        cross,
        gse_bonds,
    })
}

fn remap_charges(charges: &Charges, sites: &[usize]) -> Charges {
    let remapped: Vec<crate::mps::Charge> = charges
        .charges()
        .iter()
        .map(|c| {
            let vals: Vec<[i64; 2]> = sites.iter().map(|&q| c.values()[q]).collect();
            match c.modulus() {
                Some(m) => crate::mps::Charge::modulo(m, vals),
                None => crate::mps::Charge::u1(vals),
            }
        })
        .collect();
    Charges::new(&remapped, sites.len()).expect("valid remapped charges")
}
