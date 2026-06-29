# CropMetal-ML-Framework: A Multi-Target Machine Learning Framework for Predicting Heavy Metal Accumulation in Crops

This repository contains the official source code and machine learning models for the multi-target prediction of heavy metal content in agricultural crops.

**Institutional Affiliation:** This project was developed at the:
* Hunan Provincial University Key Laboratory for Environmental and Ecological Health
* Hunan Provincial University Key Laboratory for Environmental Behavior and Control Principle of New Pollutants
* College of Environment and Resources, Xiangtan University, Xiangtan 411105, China

This framework is designed to simultaneously predict the accumulation of eight distinct heavy metals (As, Mn, Cd, Cr, Ni, Cu, Zn, Pb) in crops based on complex environmental and physicochemical variables. By utilizing a multi-output regression approach, the tool supports environmental ecological health assessments and risk mitigation strategies within the soil-crop system.

## Overview

The core of this research is a highly automated multi-target machine learning framework. Predicting the bioaccumulation of multiple heavy metals simultaneously presents a complex high-dimensional challenge. To effectively mine predictive information from environmental datasets, our architecture incorporates diverse, state-of-the-art tree-based ensemble algorithms:

* **Bagging:** Random Forest (RF)
* **Gradient Boosting:** GBDT, XGBoost, LightGBM

To maximize the predictive accuracy and robustness of this approach, we implemented an advanced hyperparameter optimization protocol utilizing **Bayesian Optimization** (via `skopt`). The pipeline handles end-to-end automated data preprocessing, rigorous 10-fold cross-validation, and extensive model interpretability to uncover the driving factors behind pollutant accumulation.

## Features

* **Multi-Target Regression:** Seamlessly handles multi-output forecasting for 8 heavy metal targets (`Y_As`, `Y_Mn`, `Y_Cd`, `Y_Cr`, `Y_Ni`, `Y_Cu`, `Y_Zn`, `Y_Pb`) simultaneously.
* **Advanced Hyperparameter Tuning:** Implementation of Bayesian Optimization to efficiently find the optimal hyperparameter spaces for RF, GBDT, XGBoost, and LightGBM models.
* **Comprehensive Multi-Model Evaluation:** A complete pipeline for training and evaluating models, automatically calculating $R^2$, RMSE, and MAE across cross-validation and hold-out test sets.
* **Model Interpretation:** Generates extensive SHAP (SHapley Additive exPlanations) summary plots for individual targets and models to identify key environmental drivers influencing heavy metal uptake.
* **Automated Visualization & Export:** Automatically creates an `output_regression/` directory containing prediction vs. true scatter plots, performance heatmaps, CV boxplots, serialized models (`.pkl`), and consolidated metric reports.

## Repository Structure

```text
.
├── output_regression/            # Auto-generated directory for models, figures, and data
│   ├── shap/                     # Auto-generated SHAP feature importance plots for each target
│   ├── all_model_metrics.xlsx    # Consolidated evaluation metrics (R2, RMSE, MAE)
│   ├── cv_comparison.png         # Boxplots of 10-fold cross-validation results
│   ├── model_comparison_R2.png   # Performance heatmaps and bar charts
│   ├── pred_vs_true_*.png        # Scatter plots of predicted vs. actual values
│   └── *.pkl                     # Serialized models, imputers, and label encoders
├── 重金属处理数据.xlsx            # Dataset containing environmental inputs and crop HM targets
├── multi_target_regression.py    # Main Python script for the multi-target modeling workflow
├── requirements.txt              # Required Python libraries
└── README.md                     # This file

```

## Getting Started

### Prerequisites

This project is developed in Python 3.8+. Ensure you have Python installed. We highly recommend using a virtual environment (e.g., conda or venv).

### Installation

1. Clone the repository:

```bash
git clone [https://github.com/RaySinclair01/CropMetal-ML-Framework.git](https://github.com/RaySinclair01/CropMetal-ML-Framework.git)
cd CropMetal-ML-Framework

```

2. Install the required packages using pip:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn xgboost lightgbm shap scikit-optimize openpyxl

```

### Usage

1. **Place the Dataset:** Ensure your dataset `heavy_metal_dataset.xlsx` is placed in the root directory of the cloned repository. The script is configured to read this file directly.
* *Note: The target variables must be prefixed with `Y_` (e.g., `Y_Cd`, `Y_As`), and all other columns will be automatically treated as input features.*


2. **Run the Script:** Execute the main script from your terminal. This will perform all steps: data loading, categorical encoding, missing value imputation, Bayesian optimization, cross-validation, and the generation of all visual results and models into the `output_regression/` directory.

```bash
python multi_target_regression.py

```

The script runs non-interactively (`matplotlib.use('Agg')`) and will log its progress directly to the console. The process may take some time depending on your hardware, primarily during the Bayesian optimization and SHAP value calculation phases.

Citation
If you use this code or the associated models in your research, please cite our paper:
"Strong environmental governance can drive a just transition in legacy mining regions: evidence from China's green-development model"

## License

This project is licensed under the MIT License - see the [LICENSE](https://www.google.com/search?q=LICENSE) file for details.
