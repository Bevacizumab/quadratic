import numpy as np
import matplotlib.pyplot as plt

import numpy.polynomial.polynomial as P
import numpy.polynomial.chebyshev as C


def mono_exact(n, x):
    coefficients = np.zeros(n+1)
    coefficients[n] = 1.0
    
    return P.polyval(x,coefficients)


def mono_cheb_coefficients(n, d):
    # Chebyshev coefficients of p_{n,d}(x)
    coefficients = np.zeros(n+1)
    coefficients[n] = 1.0

    degree = min(n, d)

    return C.poly2cheb(coefficients)[:degree + 1]


def mono_approx(n, delta, x):
    coefficients = np.zeros(n+1)
    coefficients[n] = 1.0
    
    d = int(np.ceil(np.sqrt(2*n*np.log(2/delta))))
    degree = min(n, d)
    
    truncated_coefficients = mono_cheb_coefficients(n, d)

    return C.chebval(x, truncated_coefficients)


def mono_approx_opt_deg(n, delta):
    coefficients = np.zeros(n+1)
    coefficients[n] = 1.0
    
    cheb_coefficients = C.poly2cheb(coefficients)

    # The maximum error is at x = 1
    # As all coefficients are nonnegative and T_n(x) = 1,
    # it is sufficient to see only x = 1 for the error.
    # So, the error is 1 - (the sum of the truncated coefficients)
    error = 1.0 - np.cumsum(cheb_coefficients)
    degree = int(np.argmax(error <= delta))
    
    return min(n,degree), error[degree]


def mono_approx_opt(n, delta, x):
    
    d, _ = mono_approx_opt_deg(n, delta)
    
    truncated_coefficients = mono_cheb_coefficients(n, d)

    return C.chebval(x, truncated_coefficients)


if __name__ == "__main__":

    n_points = 101
    tick_width = 10

    x = np.linspace(-1,1,1001)
    delta = 10**(-3)

    degrees = np.arange(0,n_points - 1,2)
    degrees_approx_opt = []
    errors_opt = []
    for n in degrees:
        degree, error = mono_approx_opt_deg(n, delta)
        degrees_approx_opt.append(degree)
        errors_opt.append(error)

    # Plot Degree
    fig1, ax1 = plt.subplots()
    degrees_approx = []
    for n in degrees:
        degrees_approx.append(min(n, int(np.ceil(np.sqrt(2*n*np.log(2/delta))))))
    ax1.set_xlabel(r"Degree ($n$)", fontsize=14)
    ax1.set_ylabel("Degree of the Chebyshev series", fontsize=14)
    ax1.set_xticks(range(0,n_points,tick_width))
    ax1.set_yticks(range(0,n_points,tick_width))
    ax1.set_ylim(0,n_points - 1)
    ax1.plot(degrees, degrees, color="black", label=r"Original degree ($n$)")
    ax1.plot(degrees, degrees_approx, color="#0072B2", label=r"Chebyshev polynomial approximation degree ($d$)")
    ax1.plot(degrees, degrees_approx_opt, color="#D55E00", label="Minimal Chebyshev series truncation degree")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("/root/src/data/monomial.png", dpi=300)

    # Plot Error
    fig2, ax2 = plt.subplots()
    errors = []
    for n in degrees:
        errors.append(np.max(np.abs(mono_approx(n, delta, x) - mono_exact(n,x))))
    # Mask when no errors
    errors = np.array(errors)
    errors[np.array(degrees_approx) == degrees] = np.nan
    errors_opt = np.array(errors_opt)
    errors_opt[np.array(degrees_approx_opt) == degrees] = np.nan

    ax2.set_xlabel(r"Degree ($n$)", fontsize=14)
    ax2.set_ylabel("Uniform norm error", fontsize=14)
    ax2.set_xticks(range(0,n_points,tick_width))
    ax2.semilogy(degrees, errors, color="#0072B2", label="Chebyshev polynomial approximation")
    ax2.semilogy(degrees, errors_opt, color="#D55E00", label="Minimal Chebyshev series truncation")
    ax2.axhline(delta, color="gray", ls="--", label=r"$\delta$")
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("/root/src/data/monomial_errors.png", dpi=300)

    print(f"Max approx deg: {np.max(degrees_approx)}")
    print(f"Max approx deg (min): {np.max(degrees_approx_opt)}")
