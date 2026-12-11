import openfermionpyscf as ofpyscf
import openfermion as of
import openfermion.linalg as oflinalg
import numpy as np
import scipy as sp


def molecular_hamiltonian(
    d:float, basis:str | None = None
) -> tuple[of.FermionOperator, int, int]:
    """Construct a molecular Hamiltonian (of.FermionOperator)
    """
    
    if d <= 0:
        raise ValueError("Internuclear distance should be positive")

    # "sto-3g", "6-31g", "cc-pvdz", "cc-pvtz"
    if basis == None:
        basis = "sto-3g"   
    multiplicity = 1
    charge = 0

    # https://cccbdb.nist.gov/exp2x.asp?casno=1333740
    geometry = [
        ("H", (0.0, 0.0, 0.0)),
        ("H", (0.0, 0.0, d))  # 0.7414
    ]
    n_electrons = 2
    
    # Molecular Hamiltonian
    hmt = ofpyscf.generate_molecular_hamiltonian(
        geometry,
        basis,
        multiplicity,
        charge
    )

    # n_qubits = # of spin orbitals
    n_qubits = hmt.n_qubits
    print(f"# of qubits: {n_qubits}")
    print(f"# of electrons: {n_electrons}")

    # Convert to of.FermionOperator
    hmt_fo = of.get_fermion_operator(hmt)

    return hmt_fo, n_qubits, n_electrons


def molecular_hamiltonian_num_preserved(
    hmt_fo:of.FermionOperator, n_qubits:int, n_electrons:int
) -> sp.sparse.csc_matrix:
    """Construct a number preserving sparse Hamiltonian (of.FermionOperator)
    """

    ref = ref_state(n_qubits, n_electrons)

    # When a Slater determinant is the reference state,
    # set spin_preserving=True
    # because all Slater determinants are eigenstates of S_z (S_z)
    hmt_num_preserved = oflinalg.get_number_preserving_sparse_operator(
        fermion_op=hmt_fo,
        num_qubits=n_qubits,
        num_electrons=n_electrons,
        spin_preserving=True,
        reference_determinant=ref,
        # when excitation_level=None, 
        # all excitations from the reference state is considered
        excitation_level=None
    )

    return hmt_num_preserved


def ref_state(n_qubits:int, n_electrons:int) -> np.ndarray:
    """Generate a Hartree-Fock state as a reference state (np.ndarray(bool))
    
    e.g. |111100> (6 qubits, 4 electrons)
    """

    return np.array([i < n_electrons for i in range(n_qubits)])


def sd_vector(fci_dim:int, index:int) -> np.ndarray:
    """Generate a vector representation of a Slater Determinant

    For a Hartree-Fock state, index = 0
    """
    SD = np.zeros(fci_dim, dtype=np.complex128)
    SD[index] = 1.0

    return SD

