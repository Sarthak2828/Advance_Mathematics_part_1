import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
def solve_assignment():
    ROLL_NUMBER = 102303497
    DATA_PATH = r"C:\Users\SARTHAK GABA\Manager\Thapar\3rd year\evensem (6th sem)\predictive stats\datasets\India Air Quality Data\data.csv"

    print("Loading dataset...")
    try:
        df = pd.read_csv(DATA_PATH, low_memory=False, encoding='latin1')
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATA_PATH}")
        return

    if 'no2' not in df.columns:
        print("Error: 'no2' column not found in dataset.")
        return

    x = df['no2'].dropna().values
    print(f"Loaded {len(x)} samples for no2.")

    r = ROLL_NUMBER
    a_r = 0.05 * (r % 7)
    b_r = 0.3 * ((r % 5) + 1)

    z = x + a_r * np.sin(b_r * x)

    print(f"Transformation Parameters: a_r = {a_r}, b_r = {b_r}")

    def target_pdf(z_val, c, lam, mu):
        return c * np.exp(-lam * (z_val - mu)**2)

    mu_opt = np.mean(z)
    sigma = np.std(z)
    
    if sigma == 0:
        sigma = 1.0

    lam_opt = 1.0 / (2 * sigma**2)
    c_opt = 1.0 / (sigma * np.sqrt(2 * np.pi))

    print("-" * 30)
    print("Learned Parameters:")
    print(f"Lambda     : {lam_opt:.6f}")
    print(f"Mu         : {mu_opt:.6f}")
    print(f"c          : {c_opt:.6f}")
    print("-" * 30)

    plt.figure(figsize=(10, 6))
    plt.hist(z, bins=100, density=True, alpha=0.6, color='skyblue', label='Transformed Data (z)')

    z_min, z_max = min(z), max(z)
    z_range = z_max - z_min
    z_plot = np.linspace(z_min - 0.1*z_range, z_max + 0.1*z_range, 1000)

    p_plot = target_pdf(z_plot, c_opt, lam_opt, mu_opt)
    plt.plot(z_plot, p_plot, 'r-', linewidth=2, label=f'Fitted PDF')

    plt.xlabel('Transformed Variable (z)')
    plt.ylabel('Probability Density')
    plt.title(f'PDF Estimation for Roll {ROLL_NUMBER}')
    plt.legend()
    plt.grid(True, alpha=0.3)

    output_image = "pdf_fit_result.png"
    plt.savefig(output_image)
    print(f"Graph saved to {output_image}")
    plt.show()

if __name__ == "__main__":
    solve_assignment()
