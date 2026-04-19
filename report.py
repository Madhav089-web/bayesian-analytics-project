from fpdf import FPDF
import matplotlib.pyplot as plt
import pandas as pd
import os

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Bayesian AR(1) Analysis Report', 0, 1, 'C')
        self.ln(10)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

def generate_pdf_report(df, stats, model_results, mu_n, tau_n_sq, fig_static):
    pdf = PDF()
    pdf.add_page()
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '1. Dataset Preview (First 20 Rows)', 0, 1)
    pdf.ln(2)
    
    df_preview = df.head(20).copy()
    for col in df_preview.columns:
        if pd.api.types.is_datetime64_any_dtype(df_preview[col]):
            df_preview[col] = df_preview[col].dt.strftime('%Y-%m-%d %H:%M')
        elif pd.api.types.is_float_dtype(df_preview[col]):
            df_preview[col] = df_preview[col].map('{:.4f}'.format)
            
    table_data = [df_preview.columns.tolist()] + df_preview.values.tolist()
    pdf.set_font('Arial', '', 9)
    with pdf.table(borders_layout="SINGLE_TOP_LINE", cell_fill_color=(240, 240, 240), cell_fill_mode="ROWS") as table:
        for row in table_data:
            table.row(row)
    pdf.ln(5)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '2. Dataset Summary', 0, 1)
    pdf.set_font('Arial', '', 11)
    for key, val in stats.items():
        pdf.cell(0, 8, f'{key}: {val:.4f}', 0, 1)
    pdf.ln(5)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '3. Bayesian AR(1) Model Implementation', 0, 1)
    pdf.set_font('Arial', 'I', 11)
    pdf.cell(0, 8, 'Equation: y_t = phi * y_{t-1} + epsilon', 0, 1)
    pdf.ln(2)
    pdf.set_font('Arial', '', 11)
    pdf.cell(0, 8, f'Posterior Mean (phi): {mu_n:.4f}', 0, 1)
    pdf.cell(0, 8, f'Posterior Variance: {tau_n_sq:.4f}', 0, 1)
    pdf.ln(5)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '4. Model Evaluation Metrics', 0, 1)
    pdf.ln(2)
    
    metrics_table_data = [
        ["Metric", "Value", "Description"],
        ["Log-Likelihood", f"{model_results['Log-Likelihood']:.4f}", "Measures goodness of fit"],
        ["AIC", f"{model_results['AIC']:.4f}", "Akaike Information Criterion"],
        ["BIC", f"{model_results['BIC']:.4f}", "Bayesian Information Criterion"]
    ]
    
    pdf.set_font('Arial', '', 10)
    with pdf.table(borders_layout="SINGLE_TOP_LINE", cell_fill_color=(230, 240, 255), cell_fill_mode="ROWS") as table:
        for row in metrics_table_data:
            table.row(row)
    pdf.ln(10)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, '5. Visualizations', 0, 1)
    
    temp_plot_path = "temp_report_plots.png"
    fig_static.savefig(temp_plot_path, dpi=300)
    pdf.image(temp_plot_path, x=10, y=None, w=190)
    
    report_filename = "bayesian_analysis_report.pdf"
    pdf.output(report_filename)
    
    if os.path.exists(temp_plot_path):
        os.remove(temp_plot_path)
        
    return report_filename
