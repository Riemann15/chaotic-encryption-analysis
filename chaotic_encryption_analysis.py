
import numpy as np
import hashlib
import matplotlib.pyplot as plt

def key_to_initial_conditions(secret_key):
    key_hash = hashlib.sha256(secret_key.encode()).hexdigest()
    x0_real = int(key_hash[:8], 16) / 2**32
    x0_imag = int(key_hash[8:16], 16) / 2**32
    alpha = 0.5 + (int(key_hash[16:24], 16) % 100) / 100
    beta = 2 * np.pi
    return complex(x0_real, x0_imag + 1e-3), alpha, beta

def complex_map(z, c, alpha, beta, noise_level=0.05):
    try:
        mapping = beta / np.sqrt(z) + c * (np.log(z))**(-alpha)
        # Add complex noise
        noise = noise_level * (np.random.rand() - 0.5 + 1j * (np.random.rand() - 0.5))
        return mapping + noise
    except Exception:
        return complex(0.5, 0.5)

def generate_lyapunov_sequence(length, x0, c, alpha, beta):
    x = x0
    sequence = []
    for _ in range(length):
        x = complex_map(x, c, alpha, beta)
        if not np.isfinite(x.real) or not np.isfinite(x.imag):
            x = complex(0.5, 0.5)
        val = abs(np.tanh(x.real + x.imag)) % 1
        sequence.append(val)
    return np.array(sequence)

def encrypt_account(account_str, secret_key):
    digits = np.array([int(ch) for ch in account_str]) / 9.0
    x0, alpha, beta = key_to_initial_conditions(secret_key)
    c = 0.6 + abs(x0.real) * 0.5
    chaos_seq = generate_lyapunov_sequence(len(digits), x0, c, alpha, beta)
    encrypted = (digits + chaos_seq) % 1
    return encrypted, chaos_seq

def decrypt_account(encrypted_array, secret_key):
    x0, alpha, beta = key_to_initial_conditions(secret_key)
    c = 0.6 + abs(x0.real) * 0.5
    chaos_seq = generate_lyapunov_sequence(len(encrypted_array), x0, c, alpha, beta)
    digits = (encrypted_array - chaos_seq) % 1
    return ''.join(str(int(round(d * 9))) for d in digits)

def estimate_largest_lyapunov_exponent(x0, c, alpha, beta, iterations=1000, epsilon=1e-8):
    """Estimates the largest Lyapunov exponent numerically with noise."""
    z1 = x0
    z2 = x0 + complex(epsilon, epsilon)
    log_sum = 0.0
    for _ in range(iterations):
        z1_next = complex_map(z1, c, alpha, beta)
        z2_next = complex_map(z2, c, alpha, beta)
        if not np.isfinite(z1_next.real) or not np.isfinite(z1_next.imag) or \
           not np.isfinite(z2_next.real) or not np.isfinite(z2_next.imag):
            return np.nan  # Divergence to infinity

        distance = np.abs(z1_next - z2_next)
        log_sum += np.log(distance / epsilon)
        z1 = z1_next
        z2 = z1 + complex(epsilon, epsilon) # Reset the nearby point

    return log_sum / iterations

def plot_lyapunov_exponent_vs_parameter(secret_key, param_name, param_values, iterations=500):
    """Plots the estimated largest Lyapunov exponent against a given parameter with noise."""
    lyapunov_exponents = []
    x0_base, alpha_base, beta_base = key_to_initial_conditions(secret_key)
    c_base = 0.6 + abs(x0_base.real) * 0.5

    for val in param_values:
        if param_name == 'alpha':
            x0 = x0_base
            alpha = val
            beta = beta_base
            c = c_base
        elif param_name == 'beta':
            x0 = x0_base
            alpha = alpha_base
            beta = val
            c = c_base
        elif param_name == 'c':
            x0 = x0_base
            alpha = alpha_base
            beta = beta_base
            c = val
        elif param_name == 'x0_real':
            x0 = complex(val, x0_base.imag)
            alpha = alpha_base
            beta = beta_base
            c = 0.6 + abs(x0.real) * 0.5
        elif param_name == 'x0_imag':
            x0 = complex(x0_base.real, val)
            alpha = alpha_base
            beta = beta_base
            c = 0.6 + abs(x0.real) * 0.5
        else:
            raise ValueError(f"Invalid parameter name: {param_name}")

        lyapunov = estimate_largest_lyapunov_exponent(x0, c, alpha, beta, iterations)
        lyapunov_exponents.append(lyapunov)

    plt.figure(figsize=(10, 6))
    plt.plot(param_values, lyapunov_exponents)
    plt.xlabel(param_name)
    plt.ylabel("Largest Lyapunov Exponent")
    plt.title(f"Largest Lyapunov Exponent vs. {param_name} (Secret Key: '{secret_key}') with Noise")
    plt.grid(True)
    plt.show()

# Example usage
if __name__ == "__main__":
    secret_key = "my_secret_key"
    account_str = "123456789"
    encrypted, chaos_seq = encrypt_account(account_str, secret_key)
    decrypted = decrypt_account(encrypted, secret_key)

    print("\nEncrypted:", encrypted)
    print("Decrypted:", decrypted)

    x0, alpha, beta = key_to_initial_conditions(secret_key)
    c = 0.6 + abs(x0.real) * 0.5
    lyapunov = estimate_largest_lyapunov_exponent(x0, c, alpha, beta, iterations=2000)
    print(f"\nEstimated Largest Lyapunov Exponent for initial key with noise: {lyapunov:.4f}")

    num_points = 50
    alpha_values = np.linspace(0.1, 1.0, num_points)
    plot_lyapunov_exponent_vs_parameter(secret_key, 'alpha', alpha_values)

    beta_values = np.linspace(0.1 * np.pi, 4 * np.pi, num_points)
    plot_lyapunov_exponent_vs_parameter(secret_key, 'beta', beta_values)

    c_values = np.linspace(0.1, 1.5, num_points)
    plot_lyapunov_exponent_vs_parameter(secret_key, 'c', c_values)

    x0_real_values = np.linspace(0.01, 0.99, num_points)
    plot_lyapunov_exponent_vs_parameter(secret_key, 'x0_real', x0_real_values)

    x0_imag_values = np.linspace(1e-4, 0.5, num_points)
    plot_lyapunov_exponent_vs_parameter(secret_key, 'x0_imag', x0_imag_values)
