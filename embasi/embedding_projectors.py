"""Constructing Embedding Projectors

Constructs the two supported embedding projection
matrices in EmbASI:

  1) The Manby level-shift operator
  2) The Huzinaga projection operator

The Huzinaga projection operator also contains
functionality for calculating the operator in a
monomolecular basis, as is supported in the
absolute truncation workflow.

"""
import numpy as np
from embasi.ks_array import SpinKpointArray, dagger


def _dagger(mat):
    """Conjugate transpose of a SpinKpointArray or of a bare matrix block"""
    return mat.H if isinstance(mat, SpinKpointArray) else dagger(mat)

def levelshift_projector(densmat, overlap, mu_val):
    """Calculates level-shift projection operator

    Calculate the level-shift based projection operator from
    Manby et al.[1]:
                P^{B} = /mu S^{AB} D^{B} S^{AB}
    where S^{AB} is the overlap matrix for the supermolecular system, and
    the density matrix for subsystem B.

    [1] Manby, F. R.; Stella, M.; Goodpaster, J. D.; Miller, T. F. I.
    A Simple, Exact Density-Functional-Theory Embedding Scheme.
    J. Chem. Theory Comput. 2012, 8 (8), 2564–2568.
    """
    return mu_val * (overlap @ densmat @ overlap)

def huzinaga_fock_operator(hamiltonian_hl, vemb, overlap, densmat, n_spins):
    """Calculates the full Huzinaga equation

    Parameters
    ----------
    hamiltonian_hl : SpinKpointArray or np.ndarray
        Fock/Hamiltonian matrix of the high-level (subsystem A). May be
        a full SpinKpointArray, or a single spin/k-point's bare matrix
        (e.g. as passed per-callback-invocation from an ASI callback) -
        in the latter case, pass n_spins explicitly, since a bare matrix
        carries no n_spins of its own.
    vemb : SpinKpointArray or np.ndarray
        The embedding potential calculated as H^AB - H^A
    overlap : SpinKpointArray or np.ndarray
        Supersystem overlap matrix (same shape convention as hamiltonian).
    densmat : SpinKpointArray or np.ndarray
        Density matrix of the environment (subsystem B) (same shape
        convention as hamiltonian).
    n_spins : int or None
        Number of spin channels, used to pick the -1.0 (unrestricted) vs
        -0.5 (restricted) prefactor. Defaults to hamiltonian.n_spins,
        which requires hamiltonian to be a SpinKpointArray; pass this
        explicitly when hamiltonian is a bare per-spin/k-point matrix.

    Returns
    -------
    SpinKpointArray or np.ndarray
        The full Huzinaga embedded Fock/Hamiltonian matrix
        (F_emb - (F_emb . /gamma^{B} . S.T + S . /gamma^{B} . F_emb.T))
    """

    if n_spins is None:
        n_spins = hamiltonian_hl.n_spins

    f_emb = hamiltonian_hl + vemb

    huz_projector = huzinaga_projector(f_emb, overlap, densmat, n_spins=n_spins)

    return f_emb + huz_projector

def huzinaga_projector(hamiltonian, overlap, densmat, n_spins=None):
    """Calculates the Huzinaga projection operator

    Parameters
    ----------
    hamiltonian : SpinKpointArray or np.ndarray
        Fock/Hamiltonian matrix of the environment (subsystem B). May be
        a full SpinKpointArray, or a single spin/k-point's bare matrix
        (e.g. as passed per-callback-invocation from an ASI callback) -
        in the latter case, pass n_spins explicitly, since a bare matrix
        carries no n_spins of its own.
    overlap : SpinKpointArray or np.ndarray
        Supersystem overlap matrix (same shape convention as hamiltonian).
    densmat : SpinKpointArray or np.ndarray
        Density matrix of the environment (subsystem B) (same shape
        convention as hamiltonian).
    n_spins : int or None
        Number of spin channels, used to pick the -1.0 (unrestricted) vs
        -0.5 (restricted) prefactor. Defaults to hamiltonian.n_spins,
        which requires hamiltonian to be a SpinKpointArray; pass this
        explicitly when hamiltonian is a bare per-spin/k-point matrix.

    Returns
    -------
    SpinKpointArray or np.ndarray
        The Huzinaga projector, P^{B}, of the same type as the inputs.
    """

    if n_spins is None:
        n_spins = hamiltonian.n_spins

    if n_spins > 1:
        prefactor = -1.0
    else:
        prefactor = -0.5
    # F D S^dagger + S D F^dagger: with absolute truncation these are the
    # off-diagonal blocks F_AB, S_AB, so S^dagger is S_BA, which for complex
    # (k-point) matrices is the conjugate transpose, not the transpose
    return prefactor * ((hamiltonian @ densmat @ _dagger(overlap)) +
                        (overlap @ densmat @ _dagger(hamiltonian)))


def huzinaga_projector_abs_trunc(atomsembed):
    """Calculates the Huzinaga projector for the absolute-truncation/
    freeze-and-thaw workflow

    Used by AtomsEmbed.run_embasi_diag_emb_pot. Reads
    atomsembed.huzinaga_ovlp_in, atomsembed.huzinaga_dm_in and
    atomsembed.embedding_ham_in (the supersystem overlap, environment
    density and embedding Hamiltonian set up by run_emb_scf/
    run_embasi_diag_emb_pot), and - when atomsembed.truncate is set -
    restricts the full-basis projector to the layer's truncated basis.

    Parameters
    ----------
    atomsembed : AtomsEmbed
        The subsystem AtomsEmbed instance (A_LL or B_LL) computing its
        own projector against the (implicit) other fragment.

    Returns
    -------
    SpinKpointArray
        The Huzinaga projector, P^{B}.
    """

    projector = {}
    for PiS, PiK in atomsembed.embedding_ham_in.keys():
        projector[(PiS,PiK)] = huzinaga_projector(atomsembed.embedding_ham_in[PiS, PiK],
                                                  atomsembed.huzinaga_ovlp_in[PiS, PiK],
                                                  atomsembed.huzinaga_dm_in[PiS, PiK],
                                                  n_spins=atomsembed.embedding_ham_in.n_spins)

    projector = SpinKpointArray(projector, atomsembed.n_spins, atomsembed.n_kpoints)

    # The environment density is zero outside its own fragment, so the
    # truncated full-basis projector equals F_AB D_BB S_BA + S_AB D_BB F_BA
    if atomsembed.truncate:
        return atomsembed.full_mat_to_truncated(projector)

    return projector
