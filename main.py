import numpy as np
import scipy as sp
import molecule
import matplotlib.pyplot as plt
import approximation_mono


if __name__ == "__main__":
    
    d = 2.0

    hmt_fo, n_qubits, n_electrons = molecule.molecular_hamiltonian(d, "cc-pvtz")

    hmt = molecule.molecular_hamiltonian_num_preserved(hmt_fo, n_qubits, n_electrons)
    print(f"Dimension of Hamiltonian: {np.shape(hmt)}")
    
    eigenvals, eigenvecs = np.linalg.eigh(hmt.toarray())
    print(f"2-norm of Hamiltonian: {np.max(np.abs(eigenvals))}")

    full_ci_dim = np.shape(hmt)[0]

    initial_state = molecule.sd_vector(full_ci_dim, 0)

    overlaps = eigenvecs.conj().T @ initial_state
    overlaps_sq = np.abs(overlaps)**2
    assert np.isclose(1.0, overlaps_sq.sum()), "Did not sum to 1.0"

    # All overlaps are real as the Hamiltonian is real.
    # Ensure positive sign conventions to eigenvectors and overlaps
    signs = np.where(overlaps.real < 0, -1.0, 1.0)
    eigenvecs = eigenvecs * signs
    overlaps = overlaps * signs

    # Copy unfiltered overlaps, overlaps_sq
    overlaps_unfiltered = overlaps.copy()
    overlaps_sq_unfiltered = overlaps_sq.copy()

    # Filtering
    print("Searching for large overlaps")
    for index, element in enumerate(overlaps_sq):
        if element > 10**(-4):
            print(f"{index} {eigenvals[index]}")
    print("Finished the search \n")

    Delta = 10**(-2)  # for filtering
    delta = 10**(-4)  # for approximation
    degree = int(np.floor(4.0/Delta**2))
    print(f"Original degree: {degree}")
    
    index1, index2 = 0, 22
    print(f"E_1 (before normalization) = {eigenvals[index1]}")
    print(f"E_2 (before normalization) = {eigenvals[index2]}")
    eigenvals = eigenvals / np.max(np.abs(eigenvals))
    
    shift1 = eigenvals[index1] 
    shift2 = eigenvals[index2]
    coefficient = abs(overlaps[index2]/overlaps[index1])
    
    print(f"E_1 = {eigenvals[index1]}")
    print(f"E_2 = {eigenvals[index2]}")
    print(f"Overlap 1: {overlaps[index1]}")
    print(f"Overlap 2: {overlaps[index2]}")

    print(f"coefficient: {coefficient}")

    deg_linear_comb, _ = approximation_mono.mono_approx_opt_deg(degree, delta / (1.0 + coefficient))
    deg_original, _ = approximation_mono.mono_approx_opt_deg(degree, delta)

    print(f"Rescaled approximation error for the linear combination: {delta / (1.0 + coefficient)}")
    print(f"Deg (linear combination): {deg_linear_comb}")
    print(f"Deg (single filter): {deg_original}")

    filtering1 = approximation_mono.mono_approx_opt(degree, delta / (1.0 + coefficient), np.cos((eigenvals - shift1) / 2.0))
    filtering2 = approximation_mono.mono_approx_opt(degree, delta / (1.0 + coefficient), np.cos((eigenvals - shift2) / 2.0))
    overlaps = overlaps * (coefficient * filtering1 + filtering2)

    overlaps_sq = np.abs(overlaps)**2
    success_prob = overlaps_sq.sum()
    print(f"Success probability: {success_prob}")
    overlaps_sq = overlaps_sq / success_prob 

    # Computing the state fidelity of the filtered and equal superposition
    equal_superposition = np.zeros(full_ci_dim, dtype=np.complex128)
    equal_superposition[index1] = 1.0 / np.sqrt(2)
    equal_superposition[index2] = 1.0 / np.sqrt(2)
    state_fidelity = np.abs(np.vdot(equal_superposition, overlaps))**2 / success_prob
    print(f"State Fidelity of the filtered state: {state_fidelity}")

    print(f"First 26 normalized energies: {eigenvals[:26]}")
    print(f"Filtered, post-selected overlap1: {overlaps_sq[index1]}")
    print(f"Filtered, post-selected overlap2: {overlaps_sq[index2]}")
    
    print(f"Filtered squared overlaps: {overlaps_sq[:26]}")
    print(f"Unfiltered squared overlaps: {overlaps_sq_unfiltered[:26]}")

    # Plot: unfiltered (top) and filtered (bottom)
    fig, axes = plt.subplots(2, 1, figsize=(8,8), sharex=True)
    panels = [
        (overlaps_sq_unfiltered, r"$|\mathrm{Overlap}|^2$", "(a)"),
        (overlaps_sq, r"$|\mathrm{Overlap}|^2$", "(b)"),
    ]
    for ax, (weights, ylabel, label) in zip(axes, panels):
        ax.vlines(eigenvals[:index2 + 4], 0, weights[:index2 + 4], linestyle="solid", linewidth=3, colors="green")
        ax.set_xlabel("Normalized energy", fontsize=16)
        ax.set_ylabel(ylabel, fontsize=16)
        ax.set_title(label, loc="left", fontsize=16, fontweight="bold")
        ax.tick_params(labelbottom=True)
        ax.set_xlim(-0.14, 0.00)
        ax.set_xticks(np.linspace(-0.14, 0.0, 8))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=1, color="whitesmoke", which="both")
    fig.tight_layout()
    fig.savefig(f"data/overlap_spectrum.png", dpi=300)
    print("Done - Spectrum")

