import numpy as np
from scipy import special
import matplotlib.pyplot as plt

from approximation_mono import mono_cheb_coefficients
import numpy.polynomial.chebyshev as C


def taylor_degree_ref(beta, delta):
    """This degree is not for the Chebyshev polynomial approximation
    """
    # The Taylor expansion itself uses np.log(1/delta), not np.log(2/delta)
    return int(np.ceil(max(beta*np.e**2, np.log(1/delta))))


def taylor_degree(beta, delta):
    """This Taylor degree is for the Chebyshev polynomial approximation
    """
    return int(np.ceil(max(beta*np.e**2, np.log(2/delta))))


def exp_approx_degree(beta, delta):
    t = taylor_degree(beta, delta)
    return min(t, int(np.ceil(np.sqrt(2*t*np.log(4/delta)))))


def taylor_coefficient(beta, k):
    # exp(-beta) * (-beta)^k / k! for k = 0, ..., t (logs avoid overflow for large beta)
    # log(exp(-beta) \beta^k / k!) = -\beta + k \log \beta - \log(k!),
    # where \log(k!) = gammaln(k+1)
    
    # 1. Compute -\beta + k \log \beta - \log(k!)
    # 2. Take its exponential to prevent overflow
    # 3. The sign in (-beta)^k is multiplied to it as a factor (-1.0)^k
    
    # k = np.arange(t+1)
    return ((-1.0)**k) * np.exp(-beta + k*np.log(beta) - special.gammaln(k+1))


def exp_cheb_coefficients(beta, t, d):
    # Chebyshev coefficients of 
    # q_{beta,t,d}(x) = exp(-beta) * sum_{i=0}^{t} (-beta)^i / i! * p_{i,d}(x)
    coefficients = np.zeros(min(t, d) + 1)

    for k in range(t+1):
        # exp(-beta) * (-beta)^k / k! (logs avoid overflow for large beta)
        weight = taylor_coefficient(beta, k)
        mono_coefficients = mono_cheb_coefficients(k, d)
        coefficients[:len(mono_coefficients)] += weight * mono_coefficients

    return coefficients


def exp_approx(beta, delta, x):
    # q_{beta,t,d}(x)
    t = taylor_degree(beta, delta)
    d = exp_approx_degree(beta, delta)
    return C.chebval(x, exp_cheb_coefficients(beta, t, d))


def exp_exact(beta, x):
    return np.exp(-beta*(1 + x))


def exp_approx_opt_deg(beta, delta):
    t = taylor_degree(beta, delta)
    d = exp_approx_degree(beta, delta)
    coefficients = exp_cheb_coefficients(beta, t, d)
    
    # T_n(-1) = (-1)^n
    # Taylor expansion of exp function is positive for even n and negative for odd n
    # Then the error is maximum at x = -1 (coefficient * T_n(-1) is positive).
    error = 1.0 - np.cumsum(np.abs(coefficients))
    degree = int(np.argmax(error <= delta))

    return degree, error[degree]


if __name__ == "__main__":

    x = np.linspace(-1,1,1001)
    delta = 10**(-3)
    betas = np.arange(1,101)
    
    degrees_taylor = []
    degrees_approx = []
    degrees_approx_opt = []
    errors = []
    errors_opt = []
    
    for beta in betas:
        degrees_taylor.append(taylor_degree_ref(beta, delta))
        degrees_approx.append(exp_approx_degree(beta, delta))
        errors.append(np.max(np.abs(exp_exact(beta,x) - exp_approx(beta, delta, x))))

        degree, error = exp_approx_opt_deg(beta, delta)
        degrees_approx_opt.append(degree)
        errors_opt.append(error)

    # Plot Degree
    fig1, ax1 = plt.subplots()
    ax1.set_xlabel(r"$\beta$", fontsize=14)
    ax1.set_ylabel("Degree of the series", fontsize=14)
    ax1.set_xticks(range(0,101,10))
    ax1.set_yticks(range(0,801,50))
    ax1.set_ylim(0, 800)
    ax1.plot(betas, degrees_taylor, color="black", label=r"Taylor series truncation degree ($t_\beta$)")
    ax1.plot(betas, degrees_approx, color="#0072B2", label=r"Chebyshev polynomial approximation degree ($d$)")
    ax1.plot(betas, degrees_approx_opt, color="#D55E00", label="Minimal Chebyshev series truncation degree")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    fig1.tight_layout()
    fig1.savefig("/root/src/data/exponential.png", dpi=300)

    # Plot Error
    fig2, ax2 = plt.subplots()
    ax2.set_xlabel(r"$\beta$")
    ax2.set_ylabel("Uniform norm error")
    ax2.semilogy(betas, errors, color="#0072B2", label="Chebyshev polynomial approximation")
    ax2.semilogy(betas, errors_opt, color="#D55E00", label="Minimal Chebyshev series truncation")
    ax2.axhline(delta, color="gray", ls="--", label=r"$\delta$")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    fig2.tight_layout()
    fig2.savefig("/root/src/data/exponential_errors.png", dpi=300)

    print(f"Max approx deg: {np.max(degrees_approx)}")
    print(f"Max approx deg (min): {np.max(degrees_approx_opt)}")
