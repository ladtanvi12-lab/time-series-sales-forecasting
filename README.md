# 📊 Retail Sales Intelligence – Time Series Sales Forecasting

An interactive **Retail Sales Forecasting and Business Analytics Web Application** built using Python and Streamlit. This project analyzes historical Walmart sales data, identifies sales trends, provides business insights, and generates future weekly sales forecasts through an interactive dashboard.

---

## 🚀 Project Overview

Retail businesses need accurate sales forecasts to manage inventory, understand customer demand, and make better business decisions.

This project provides an interactive dashboard that analyzes historical retail sales data and estimates future sales using historical patterns.

Users can select stores and departments, explore sales performance, visualize trends, generate future sales forecasts, and download prediction reports.

## 🎯 Project Objectives

- Analyze historical retail sales data.
- Identify weekly, monthly, and yearly sales trends.
- Compare sales performance across stores and departments.
- Understand the impact of holidays on sales.
- Generate future weekly sales forecasts.
- Evaluate prediction performance using statistical metrics.
- Provide an interactive business intelligence dashboard.

## ✨ Key Features

### 1. Business Overview
- Total sales analysis.
- Average weekly sales.
- Highest weekly sales.
- Total sales records.
- Historical sales trend visualization.

### 2. Sales Analysis
- Monthly sales analysis.
- Yearly sales comparison.
- Holiday vs non-holiday sales analysis.
- Interactive date-based filtering.

### 3. Future Sales Forecasting
- Select forecasting period from 1 to 12 weeks.
- Generate future sales predictions.
- Historical vs future sales visualization.
- Actual vs predicted sales comparison.
- Forecast performance evaluation.

### 4. Performance Evaluation
The application calculates:

- MAE – Mean Absolute Error
- RMSE – Root Mean Squared Error
- MAPE – Mean Absolute Percentage Error

### 5. Data Explorer
- Explore historical sales records.
- View dataset information.
- Check missing values.
- Download selected sales data.

### 6. Download Reports
- Download future sales forecasts as CSV.
- Export filtered retail sales data.

---

## 📂 Dataset Information

**Dataset:** Walmart Store Sales Forecasting Dataset

The dataset contains historical weekly sales information for different Walmart stores and departments.

**Main attributes:**

| Column | Description |
|---|---|
| Store | Store identification number |
| Dept | Department identification number |
| Date | Weekly sales date |
| Weekly_Sales | Weekly sales amount |
| IsHoliday | Holiday indicator |
| Temperature | Temperature information |
| Fuel_Price | Fuel price information |
| MarkDown1–5 | Promotional markdown information |
| CPI | Consumer Price Index |
| Unemployment | Unemployment rate |
| Type | Store type |
| Size | Store size |

**Dataset size:** Approximately 421,570 records in the merged sales dataset.

Dataset source: [Walmart Recruiting – Store Sales Forecasting (Kaggle)](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting)

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Forecasting and evaluation |
| Plotly | Interactive visualizations |
| Streamlit | Web application development |
| GitHub | Version control and project hosting |

---

## 📁 Project Structure

Time-Series-Sales-Forecasting/
│
├── app.py
│
├── cleaned_walmart_sales.csv
│
├── Requirements.txt
│
├── TimeSeriesSalesForecasting.ipynb
│
└── README.md

---

## ⚙️ Installation and Setup

### Step 1: Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/Time-Series-Sales-Forecasting.git
```

### Step 2: Navigate to the project folder

```bash
cd Time-Series-Sales-Forecasting
```

### Step 3: Install dependencies

```bash
python -m pip install -r Requirements.txt
```

### Step 4: Run the Streamlit application

```bash
python -m streamlit run app.py
```

### Step 5: Open the application

http://localhost:8501

---

## 📊 Model Performance Evaluation

The application evaluates sales forecasting performance using:

**MAE:** Measures the average absolute difference between actual and predicted sales.

**RMSE:** Measures prediction error while giving greater weight to larger errors.

**MAPE:** Measures prediction error as a percentage of actual sales, excluding zero-valued observations.

Lower error values generally indicate better forecasting performance.

---

## 🔮 Future Scope

- Add multiple forecasting approaches and compare their performance.
- Introduce advanced seasonal forecasting.
- Include promotion and holiday effects in future predictions.
- Add interactive inventory management.
- Develop automated sales reports.
- Integrate real-time retail sales data.
- Deploy the application online.
- Add customer demand and product-level forecasting.

---

## 💡 Applications

- Retail business planning.
- Inventory management.
- Sales performance monitoring.
- Demand forecasting.
- Business intelligence.
- Decision support systems.

---

---

## 📜 License

This project is developed for educational, academic, and portfolio purposes.

---

⭐ If you find this project useful, consider giving this repository a star!

**Thank you for visiting my project!**
