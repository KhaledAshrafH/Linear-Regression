<div align="center">

<img src="assets/Linear-Regression-cover-rounded.png" alt="Linear Regression cover" width="100%" />

# Linear Regression

**Multivariate linear regression written from scratch with NumPy and batch gradient descent, predicting car prices from weight, engine size and fuel economy, with a cost curve for every iteration.**

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib" />
</p>

<a href="https://khaledashraf.vercel.app/en/projects/linear-regression"><b>Portfolio</b></a> &nbsp;•&nbsp; <a href="https://github.com/KhaledAshrafH/Linear-Regression/issues"><b>Report an Issue</b></a>

</div>

---

## 📖 About

**Linear Regression** predicts a **car's price** from four of its specs. Everything is written **from scratch**: the hypothesis, the cost function, gradient descent and the score. NumPy does the matrix maths and pandas loads the data. No model from a library is used.

| | |
|---|---|
| 🗂️ **Dataset** | `car_data.csv`: 205 cars, 26 columns (ID, name, 23 specs, price) |
| 🔧 **Features** | `curbweight`, `enginesize` (price rises with them) · `citympg`, `highwaympg` (price falls with them) |
| ✂️ **Split** | Shuffled, then the first **160** cars train and the other **45** test |
| 🧮 **Training** | Batch gradient descent · learning rate **0.005** · **1,500** iterations · random starting weights |
| 📏 **Score** | **R²** on the 45 test cars (printed as `Accuracy`) |
| 📉 **Output** | Final weights, the R² score and a plot of the cost after every iteration |

## 🔄 How It Works

```mermaid
flowchart LR
    A[car_data.csv<br/>205 cars] --> B[Keep 4 features<br/>+ price]
    B --> C[Shuffle rows]
    C --> D[Min–max scale<br/>features and price to 0–1]
    D --> E[Add x0 = 1<br/>for the intercept]
    E --> F[Split<br/>160 train · 45 test]
    F --> G[Gradient descent<br/>1,500 steps]
    G --> H[Predict test prices]
    H --> I[R² score<br/>+ cost plot]
```

The model is **h(x) = Xθ**, where X holds the four scaled features plus a column of ones, so θ₀ acts as the intercept.

| Step | Formula | Code |
|---|---|---|
| Cost | J(θ) = Σ (Xθ − y)² / 2m | `Cost_Function` |
| Update | θ ← θ − (α / m) · Xᵀ(Xθ − y) | `gradient_descent` |
| Score | R² = 1 − Σ (y − ŷ)² / Σ (y − ȳ)² | `calc_accuracy` |

All five weights are updated together in one vectorised step, and the cost is stored after each of the 1,500 iterations to draw the learning curve.

## 📊 Results

A sample run prints the five weights (θ₀ first) and the score:

```text
Final values of theta = [ 0.1556298   0.00679786  0.3044479   0.37421595 -0.41296757]
Accuracy : 27.0%
```

The split and the starting weights are random, so the score changes a lot between runs. **In 40 runs of `main.py`, R² averaged 0.53, from −0.03 to 0.78.** On the same 40 splits, the exact least-squares fit (scikit-learn `LinearRegression`) averaged **0.79**.

**Why the gap?** Gradient descent simply stops too early. With α = 0.005 the weights are still moving after 1,500 steps. Training the same code for longer closes the gap completely:

<p align="center">
  <img src="assets/lr-iterations.png" alt="Test R² against gradient-descent iterations on a log scale: about 0.54 at 1,500 iterations, levelling off near the least-squares value of 0.76 after about 20,000 iterations" width="100%" />
</p>

| Iterations | 1,500 (the script) | 200,000 | Least-squares solution |
|---|---|---|---|
| **Mean test R²** (40 splits) | 0.54 | **0.76** | 0.76 |

> [!TIP]
> To see it yourself, raise `iterations` (or `alpha`) in `main.py`. By about 20,000 iterations the score stops improving, and `enginesize` ends up with by far the largest weight.

## 🛠️ Tech Stack

| Area | Technologies |
|---|---|
| **Language** | Python 3 |
| **Model** | Linear regression from scratch: batch gradient descent on the squared-error cost |
| **Data** | pandas (loading, feature selection, min–max scaling), NumPy (matrix maths) |
| **Visualisation** | Matplotlib (cost per iteration) |

## 📁 Project Structure

```text
Linear-Regression
├── main.py         # LinearRegression class, preprocessing, training, R² and cost plot
├── car_data.csv    # 205 cars, 26 columns
└── LICENSE.md
```

## 🚀 Getting Started

**Prerequisites:** Python 3.8 or newer.

```bash
git clone https://github.com/KhaledAshrafH/Linear-Regression.git
cd Linear-Regression
pip install numpy pandas matplotlib
python main.py
```

The script prints the final weights and the R² score, then opens the cost plot. The settings live at the top of the training section in `main.py`:

| Setting | Default | What it controls |
|---|---|---|
| `iterations` | `1500` | Gradient-descent steps |
| `alpha` | `0.005` | Learning rate |
| `new_data = data[[...]]` | 4 features + `price` | Which columns are used |
| `x[0:160]` / `x[160:]` | 160 / 45 | Train / test split |

## 👥 Team

| Name | GitHub |
|---|---|
| Khaled Ashraf Hanafy | [@KhaledAshrafH](https://github.com/KhaledAshrafH) |
| Noura Ashraf Abdelnaby | [@NouraAshraff](https://github.com/NouraAshraff) |

## 📄 License

Distributed under the **MIT License**. See [`LICENSE.md`](LICENSE.md) for details.

---

<div align="center">
  <sub>Built by <a href="https://github.com/KhaledAshrafH">Khaled Ashraf</a> &nbsp;·&nbsp; <a href="https://khaledashraf.vercel.app/en">Portfolio</a> &nbsp;·&nbsp; <a href="https://linkedin.com/in/5aleda4rf">LinkedIn</a></sub>
  <br />
  <sub>If you find this project useful, consider giving it a ⭐</sub>
</div>
