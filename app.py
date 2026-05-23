import os
import json
import uuid
import io
import base64
from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from io import BytesIO
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['REPORTS_FOLDER'] = 'reports'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

SESSIONS = {}

def df_to_records(df, max_rows=100):
    df2 = df.copy()
    for col in df2.columns:
        df2[col] = df2[col].where(pd.notnull(df2[col]), None)
    return {
        "columns": list(df2.columns),
        "data": df2.head(max_rows).values.tolist(),
        "total_rows": len(df2)
    }

def analyze_df(df):
    analysis = {}
    analysis['shape'] = {'rows': int(df.shape[0]), 'cols': int(df.shape[1])}
    
    missing = df.isnull().sum()
    analysis['missing'] = {col: int(v) for col, v in missing.items() if v > 0}
    analysis['missing_pct'] = {col: round(float(v)/len(df)*100, 2) for col, v in missing.items() if v > 0}
    
    dups = int(df.duplicated().sum())
    analysis['duplicates'] = dups
    
    dtypes = {}
    for col in df.columns:
        dtypes[col] = str(df[col].dtype)
    analysis['dtypes'] = dtypes
    
    analysis['numeric_cols'] = list(df.select_dtypes(include=[np.number]).columns)
    analysis['categorical_cols'] = list(df.select_dtypes(include=['object', 'category']).columns)
    
    stats = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        stats[col] = {
            'mean': round(float(df[col].mean()), 4) if not df[col].isna().all() else None,
            'median': round(float(df[col].median()), 4) if not df[col].isna().all() else None,
            'std': round(float(df[col].std()), 4) if not df[col].isna().all() else None,
            'min': round(float(df[col].min()), 4) if not df[col].isna().all() else None,
            'max': round(float(df[col].max()), 4) if not df[col].isna().all() else None,
        }
    analysis['numeric_stats'] = stats
    
    outliers = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        out_count = int(((df[col] < (q1 - 1.5 * iqr)) | (df[col] > (q3 + 1.5 * iqr))).sum())
        if out_count > 0:
            outliers[col] = out_count
    analysis['outliers'] = outliers
    
    return analysis

def generate_charts(df):
    charts = {}
    palette = ['#6C63FF', '#FF6B6B', '#4ECDC4', '#FFE66D', '#A8E6CF', '#FF8B94']
    
    plt.rcParams.update({
        'figure.facecolor': '#0f0f1a',
        'axes.facecolor': '#1a1a2e',
        'axes.edgecolor': '#333355',
        'axes.labelcolor': '#c8c8e8',
        'xtick.color': '#c8c8e8',
        'ytick.color': '#c8c8e8',
        'text.color': '#c8c8e8',
        'grid.color': '#222244',
        'grid.alpha': 0.5,
    })
    
    # Missing values heatmap-style bar
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if len(missing) > 0:
        fig, ax = plt.subplots(figsize=(8, 4), facecolor='#0f0f1a')
        ax.set_facecolor('#1a1a2e')
        pcts = (missing / len(df) * 100).sort_values(ascending=True)
        bars = ax.barh(pcts.index, pcts.values, color=palette[1], alpha=0.85, height=0.6)
        for bar, val in zip(bars, pcts.values):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                    f'{val:.1f}%', va='center', color='#FF6B6B', fontsize=9, fontweight='bold')
        ax.set_xlabel('Missing %', fontsize=10)
        ax.set_title('Missing Values by Column', fontsize=12, fontweight='bold', color='#c8c8e8', pad=10)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f1a')
        buf.seek(0)
        charts['missing'] = base64.b64encode(buf.read()).decode()
        plt.close()
    
    # Data types donut
    dtype_counts = {}
    for col in df.columns:
        t = str(df[col].dtype)
        if 'int' in t or 'float' in t:
            dtype_counts['Numeric'] = dtype_counts.get('Numeric', 0) + 1
        elif 'object' in t or 'string' in t:
            dtype_counts['Text'] = dtype_counts.get('Text', 0) + 1
        elif 'datetime' in t:
            dtype_counts['DateTime'] = dtype_counts.get('DateTime', 0) + 1
        elif 'bool' in t:
            dtype_counts['Boolean'] = dtype_counts.get('Boolean', 0) + 1
        else:
            dtype_counts['Other'] = dtype_counts.get('Other', 0) + 1
    
    fig, ax = plt.subplots(figsize=(6, 5), facecolor='#0f0f1a')
    ax.set_facecolor('#0f0f1a')
    wedges, texts, autotexts = ax.pie(
        dtype_counts.values(), labels=dtype_counts.keys(),
        colors=palette[:len(dtype_counts)], autopct='%1.0f%%',
        pctdistance=0.75, wedgeprops=dict(width=0.5, edgecolor='#0f0f1a', linewidth=2),
        startangle=90
    )
    for text in texts:
        text.set_color('#c8c8e8')
        text.set_fontsize(10)
    for autotext in autotexts:
        autotext.set_color('#0f0f1a')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(9)
    ax.set_title('Column Data Types', fontsize=12, fontweight='bold', color='#c8c8e8', pad=10)
    plt.tight_layout()
    buf = BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f1a')
    buf.seek(0)
    charts['dtypes'] = base64.b64encode(buf.read()).decode()
    plt.close()
    
    # Numeric distributions
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols:
        n_cols_to_show = min(4, len(num_cols))
        cols_to_show = num_cols[:n_cols_to_show]
        fig, axes = plt.subplots(1, n_cols_to_show, figsize=(4*n_cols_to_show, 4), facecolor='#0f0f1a')
        if n_cols_to_show == 1:
            axes = [axes]
        for i, col in enumerate(cols_to_show):
            ax = axes[i]
            ax.set_facecolor('#1a1a2e')
            data = df[col].dropna()
            ax.hist(data, bins=20, color=palette[i % len(palette)], alpha=0.8, edgecolor='#0f0f1a', linewidth=0.5)
            ax.axvline(data.mean(), color='white', linestyle='--', linewidth=1.2, alpha=0.8, label='Mean')
            ax.set_title(col[:18], fontsize=10, fontweight='bold', color='#c8c8e8')
            ax.set_xlabel('Value', fontsize=8)
            ax.set_ylabel('Count', fontsize=8)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
        plt.suptitle('Numeric Column Distributions', fontsize=12, fontweight='bold', color='#c8c8e8', y=1.02)
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f1a')
        buf.seek(0)
        charts['distributions'] = base64.b64encode(buf.read()).decode()
        plt.close()
    
    # Correlation heatmap
    num_df = df.select_dtypes(include=[np.number])
    if len(num_df.columns) >= 2:
        corr = num_df.corr()
        fig, ax = plt.subplots(figsize=(max(6, len(corr.columns)), max(5, len(corr.columns)-1)), facecolor='#0f0f1a')
        ax.set_facecolor('#1a1a2e')
        cmap = sns.diverging_palette(240, 10, as_cmap=True)
        mask = np.zeros_like(corr, dtype=bool)
        mask[np.triu_indices_from(mask)] = True
        sns.heatmap(corr, ax=ax, cmap=cmap, center=0, mask=mask,
                    annot=True, fmt='.2f', annot_kws={'size': 8, 'color': 'white'},
                    linewidths=0.5, linecolor='#0f0f1a',
                    cbar_kws={'shrink': 0.8})
        ax.set_title('Correlation Matrix', fontsize=12, fontweight='bold', color='#c8c8e8', pad=10)
        plt.setp(ax.get_xticklabels(), rotation=45, ha='right', fontsize=8)
        plt.setp(ax.get_yticklabels(), rotation=0, fontsize=8)
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f1a')
        buf.seek(0)
        charts['correlation'] = base64.b64encode(buf.read()).decode()
        plt.close()
    
    # Outliers boxplot
    num_cols_out = df.select_dtypes(include=[np.number]).columns.tolist()
    if num_cols_out:
        show_cols = num_cols_out[:min(5, len(num_cols_out))]
        fig, ax = plt.subplots(figsize=(max(7, len(show_cols)*1.5), 4), facecolor='#0f0f1a')
        ax.set_facecolor('#1a1a2e')
        data_to_plot = [df[c].dropna().values for c in show_cols]
        bp = ax.boxplot(data_to_plot, patch_artist=True, labels=[c[:12] for c in show_cols],
                        medianprops=dict(color='white', linewidth=2),
                        whiskerprops=dict(color='#c8c8e8'),
                        capprops=dict(color='#c8c8e8'),
                        flierprops=dict(marker='o', color=palette[1], markersize=4, alpha=0.5))
        for patch, color in zip(bp['boxes'], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)
        ax.set_title('Outlier Detection (Boxplots)', fontsize=12, fontweight='bold', color='#c8c8e8', pad=10)
        ax.set_xlabel('Columns', fontsize=9)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.xticks(rotation=20, ha='right', fontsize=8)
        plt.tight_layout()
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight', facecolor='#0f0f1a')
        buf.seek(0)
        charts['outliers'] = base64.b64encode(buf.read()).decode()
        plt.close()
    
    return charts

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    ext = file.filename.rsplit('.', 1)[-1].lower()
    if ext not in ['csv', 'xlsx', 'xls']:
        return jsonify({'error': 'Only CSV and Excel files supported'}), 400
    
    session_id = str(uuid.uuid4())
    
    try:
        if ext == 'csv':
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file)
        
        analysis = analyze_df(df)
        charts = generate_charts(df)
        
        SESSIONS[session_id] = {
            'original': df.copy(),
            'current': df.copy(),
            'filename': file.filename,
            'operations_log': []
        }
        
        return jsonify({
            'session_id': session_id,
            'filename': file.filename,
            'analysis': analysis,
            'charts': charts,
            'preview': df_to_records(df)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/clean', methods=['POST'])
def clean():
    data = request.json
    session_id = data.get('session_id')
    operations = data.get('operations', [])
    
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 400
    
    df = SESSIONS[session_id]['current'].copy()
    log = []
    
    for op in operations:
        op_type = op.get('type')
        
        if op_type == 'drop_duplicates':
            before = len(df)
            df = df.drop_duplicates()
            removed = before - len(df)
            log.append(f"✅ Removed {removed} duplicate rows")
        
        elif op_type == 'fill_missing_mean':
            col = op.get('column')
            if col and col in df.columns and df[col].dtype in [np.float64, np.int64, float, int]:
                filled = df[col].isna().sum()
                df[col] = df[col].fillna(df[col].mean())
                log.append(f"✅ Filled {filled} missing values in '{col}' with mean ({df[col].mean():.2f})")
        
        elif op_type == 'fill_missing_median':
            col = op.get('column')
            if col and col in df.columns:
                filled = df[col].isna().sum()
                df[col] = df[col].fillna(df[col].median())
                log.append(f"✅ Filled {filled} missing values in '{col}' with median")
        
        elif op_type == 'fill_missing_mode':
            col = op.get('column')
            if col and col in df.columns:
                filled = df[col].isna().sum()
                mode_val = df[col].mode()
                if not mode_val.empty:
                    df[col] = df[col].fillna(mode_val[0])
                    log.append(f"✅ Filled {filled} missing values in '{col}' with mode ({mode_val[0]})")
        
        elif op_type == 'fill_missing_value':
            col = op.get('column')
            value = op.get('value', '')
            if col and col in df.columns:
                filled = df[col].isna().sum()
                df[col] = df[col].fillna(value)
                log.append(f"✅ Filled {filled} missing values in '{col}' with '{value}'")
        
        elif op_type == 'drop_missing_rows':
            col = op.get('column')
            before = len(df)
            if col and col in df.columns:
                df = df.dropna(subset=[col])
                log.append(f"✅ Dropped {before - len(df)} rows with missing '{col}'")
            else:
                df = df.dropna()
                log.append(f"✅ Dropped {before - len(df)} rows with any missing values")
        
        elif op_type == 'drop_column':
            col = op.get('column')
            if col and col in df.columns:
                df = df.drop(columns=[col])
                log.append(f"✅ Dropped column '{col}'")
        
        elif op_type == 'rename_column':
            old_name = op.get('old_name')
            new_name = op.get('new_name')
            if old_name and new_name and old_name in df.columns:
                df = df.rename(columns={old_name: new_name})
                log.append(f"✅ Renamed column '{old_name}' → '{new_name}'")
        
        elif op_type == 'strip_whitespace':
            col = op.get('column')
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.strip()
                log.append(f"✅ Stripped whitespace from '{col}'")
        
        elif op_type == 'to_lowercase':
            col = op.get('column')
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.lower()
                log.append(f"✅ Converted '{col}' to lowercase")
        
        elif op_type == 'to_uppercase':
            col = op.get('column')
            if col and col in df.columns:
                df[col] = df[col].astype(str).str.upper()
                log.append(f"✅ Converted '{col}' to uppercase")
        
        elif op_type == 'convert_dtype':
            col = op.get('column')
            dtype = op.get('dtype')
            if col and dtype and col in df.columns:
                try:
                    df[col] = df[col].astype(dtype)
                    log.append(f"✅ Converted '{col}' to {dtype}")
                except Exception as e:
                    log.append(f"❌ Could not convert '{col}' to {dtype}: {str(e)}")
        
        elif op_type == 'remove_outliers_iqr':
            col = op.get('column')
            if col and col in df.columns and df[col].dtype in [np.float64, np.int64]:
                before = len(df)
                q1 = df[col].quantile(0.25)
                q3 = df[col].quantile(0.75)
                iqr = q3 - q1
                df = df[(df[col] >= q1 - 1.5*iqr) & (df[col] <= q3 + 1.5*iqr)]
                log.append(f"✅ Removed {before - len(df)} outlier rows from '{col}' (IQR method)")
        
        elif op_type == 'standardize':
            col = op.get('column')
            if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                mean = df[col].mean()
                std = df[col].std()
                if std > 0:
                    df[col] = (df[col] - mean) / std
                    log.append(f"✅ Standardized '{col}' (z-score normalization)")
        
        elif op_type == 'normalize':
            col = op.get('column')
            if col and col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
                min_v = df[col].min()
                max_v = df[col].max()
                if max_v > min_v:
                    df[col] = (df[col] - min_v) / (max_v - min_v)
                    log.append(f"✅ Normalized '{col}' (min-max scaling to [0,1])")
    
    SESSIONS[session_id]['current'] = df
    SESSIONS[session_id]['operations_log'].extend(log)
    
    analysis = analyze_df(df)
    charts = generate_charts(df)
    
    return jsonify({
        'analysis': analysis,
        'charts': charts,
        'preview': df_to_records(df),
        'log': log,
        'all_logs': SESSIONS[session_id]['operations_log']
    })

@app.route('/reset', methods=['POST'])
def reset():
    data = request.json
    session_id = data.get('session_id')
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 400
    
    df = SESSIONS[session_id]['original'].copy()
    SESSIONS[session_id]['current'] = df
    SESSIONS[session_id]['operations_log'] = []
    
    analysis = analyze_df(df)
    charts = generate_charts(df)
    
    return jsonify({
        'analysis': analysis,
        'charts': charts,
        'preview': df_to_records(df),
        'log': ['♻️ Dataset reset to original'],
        'all_logs': []
    })

@app.route('/export', methods=['POST'])
def export():
    data = request.json
    session_id = data.get('session_id')
    fmt = data.get('format', 'csv')
    
    if session_id not in SESSIONS:
        return jsonify({'error': 'Session not found'}), 400
    
    df = SESSIONS[session_id]['current']
    
    buf = BytesIO()
    if fmt == 'csv':
        df.to_csv(buf, index=False)
        buf.seek(0)
        return send_file(buf, mimetype='text/csv', as_attachment=True, download_name='cleaned_data.csv')
    elif fmt == 'xlsx':
        df.to_excel(buf, index=False)
        buf.seek(0)
        return send_file(buf, mimetype='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet',
                         as_attachment=True, download_name='cleaned_data.xlsx')
    elif fmt == 'json':
        df.to_json(buf, orient='records', indent=2)
        buf.seek(0)
        return send_file(buf, mimetype='application/json', as_attachment=True, download_name='cleaned_data.json')

@app.route('/generate_sample', methods=['GET'])
def generate_sample():
    np.random.seed(42)
    n = 200
    df = pd.DataFrame({
        'CustomerID': range(1001, 1001+n),
        'Name': [f"Customer_{i}" for i in range(n)],
        'Age': np.where(np.random.rand(n) < 0.05, np.nan, np.random.randint(18, 70, n).astype(float)),
        'Salary': np.where(np.random.rand(n) < 0.08, np.nan, np.random.normal(55000, 15000, n)),
        'Department': np.random.choice(['Engineering', 'Sales', 'HR', 'Marketing', None], n, p=[0.3, 0.3, 0.2, 0.15, 0.05]),
        'Score': np.where(np.random.rand(n) < 0.06, np.nan, np.random.uniform(1, 100, n)),
        'Joined': pd.date_range('2018-01-01', periods=n, freq='7D').strftime('%Y-%m-%d'),
        'Region': np.random.choice(['North', 'South', 'East', 'West', '  east  ', 'NORTH'], n),
        'Revenue': np.where(np.random.rand(n) < 0.04, np.nan, np.random.exponential(10000, n)),
    })
    # Add duplicates
    dup_rows = df.sample(10, random_state=1)
    df = pd.concat([df, dup_rows], ignore_index=True)
    # Add outliers
    df.loc[df.sample(5, random_state=2).index, 'Salary'] = 500000
    
    buf = BytesIO()
    df.to_csv(buf, index=False)
    buf.seek(0)
    return send_file(buf, mimetype='text/csv', as_attachment=True, download_name='sample_data.csv')

if __name__ == '__main__':
    app.run(debug=True, port=5000)
