import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping
import warnings
warnings.filterwarnings('ignore')

plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("\n" + "="*80)
print("PREDICCION DE VENTAS MENSUALES - COMPARACION DE MODELOS")
print("="*80)

# Cargar datos
train = pd.read_csv('train.csv', low_memory=False)
store = pd.read_csv('store.csv')
df = train.merge(store, on='Store', how='left')

df['Date'] = pd.to_datetime(df['Date'])
df = df[(df['Open'] == 1) & (df['Sales'] > 0)]

STORE_ID = 1
df_store = df[df['Store'] == STORE_ID].copy()

# Agregacion mensual
df_store['YearMonth'] = df_store['Date'].dt.to_period('M')
df_monthly = df_store.groupby('YearMonth').agg({
    'Sales': 'sum',
    'Customers': 'sum',
    'Promo': 'sum',
    'DayOfWeek': 'count'
}).reset_index()

df_monthly.columns = ['YearMonth', 'MonthlySales', 'TotalCustomers', 'PromoDays', 'OperatingDays']
df_monthly['Date'] = df_monthly['YearMonth'].dt.to_timestamp()
df_monthly['Year'] = df_monthly['Date'].dt.year
df_monthly['Month'] = df_monthly['Date'].dt.month
df_monthly['Quarter'] = df_monthly['Date'].dt.quarter
df_monthly['MonthsSinceStart'] = np.arange(len(df_monthly))

print(f"\nDataset: {len(df_monthly)} meses")
print(f"Rango: {df_monthly['Date'].min()} a {df_monthly['Date'].max()}")

# Feature Engineering
print("\nCreando features...")

df_monthly['Month_Sin'] = np.sin(2 * np.pi * df_monthly['Month'] / 12)
df_monthly['Month_Cos'] = np.cos(2 * np.pi * df_monthly['Month'] / 12)

for lag in [2, 3]:
    df_monthly[f'Sales_Lag_{lag}'] = df_monthly['MonthlySales'].shift(lag)

df_monthly['Sales_RollingMean_3'] = df_monthly['MonthlySales'].rolling(window=3).mean()

df_monthly_clean = df_monthly.dropna().reset_index(drop=True)

print(f"Features creados: {len(df_monthly_clean)} meses validos")

# Division de datos
print("\n" + "="*80)
print("DIVISION DE DATOS")
print("="*80)

FORECAST_MONTHS = 6

train_size = len(df_monthly_clean) - FORECAST_MONTHS
forecast_size = FORECAST_MONTHS

historical_data = df_monthly_clean[:train_size].copy()
forecast_data = df_monthly_clean[train_size:].copy()

print(f"\nDatos historicos: {historical_data['Date'].min()} a {historical_data['Date'].max()}")
print(f"Total: {len(historical_data)} meses")
print(f"\nPeriodo de forecast: {forecast_data['Date'].min()} a {forecast_data['Date'].max()}")
print(f"Total: {len(forecast_data)} meses")

val_size = 5
train_hist = historical_data[:-val_size].copy()
val_hist = historical_data[-val_size:].copy()

print(f"\nEntrenamiento: {len(train_hist)} meses")
print(f"Validacion: {len(val_hist)} meses")

# Preparar features
feature_cols = [
    'MonthsSinceStart', 'Month', 'Quarter', 'PromoDays', 'TotalCustomers',
    'Sales_Lag_2', 'Sales_Lag_3', 'Sales_RollingMean_3',
    'Month_Sin', 'Month_Cos'
]

X_train = train_hist[feature_cols].values
y_train = train_hist['MonthlySales'].values
X_val = val_hist[feature_cols].values
y_val = val_hist['MonthlySales'].values
X_forecast = forecast_data[feature_cols].values
y_forecast_real = forecast_data['MonthlySales'].values
dates_forecast = forecast_data['Date'].values

# Normalizacion
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled = scaler_X.transform(X_val)
X_forecast_scaled = scaler_X.transform(X_forecast)

y_train_scaled = scaler_y.fit_transform(y_train.reshape(-1, 1)).flatten()
y_val_scaled = scaler_y.transform(y_val.reshape(-1, 1)).flatten()

print(f"\nDatos preparados:")
print(f"Train shape: {X_train.shape}")
print(f"Val shape: {X_val.shape}")
print(f"Forecast shape: {X_forecast.shape}")

# Regresion Lineal
print("\n" + "="*80)
print("MODELO 1: REGRESION LINEAL")
print("="*80)

lr_model = LinearRegression()
lr_model.fit(X_train_scaled, y_train_scaled)

y_forecast_pred_lr_scaled = lr_model.predict(X_forecast_scaled)
y_forecast_pred_lr = scaler_y.inverse_transform(y_forecast_pred_lr_scaled.reshape(-1, 1)).flatten()

def calculate_metrics(y_true, y_pred, model_name=""):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    r2 = r2_score(y_true, y_pred)
    
    print(f"\n{model_name}:")
    print(f"  MAE:  ${mae:,.2f}")
    print(f"  RMSE: ${rmse:,.2f}")
    print(f"  MAPE: {mape:.2f}%")
    print(f"  R2:   {r2:.4f}")
    
    return {'MAE': mae, 'RMSE': rmse, 'MAPE': mape, 'R2': r2}

lr_metrics = calculate_metrics(y_forecast_real, y_forecast_pred_lr, "Regresion Lineal")

# LSTM
print("\n" + "="*80)
print("MODELO 2: LSTM")
print("="*80)

def create_sequences(X, y, time_steps=2):
    if len(X) <= time_steps:
        return np.array([]), np.array([])
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:(i + time_steps)])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)

TIME_STEPS = 2
print(f"\nVentana temporal: {TIME_STEPS} meses")

X_train_seq, y_train_seq = create_sequences(X_train_scaled, y_train_scaled, TIME_STEPS)
X_val_seq, y_val_seq = create_sequences(X_val_scaled, y_val_scaled, TIME_STEPS)

print(f"\nSecuencias creadas:")
print(f"Train: {X_train_seq.shape}")
print(f"Val: {X_val_seq.shape}")

if len(X_train_seq) > 0 and len(X_val_seq) > 0:
    lstm_model = Sequential([
        LSTM(16, activation='relu', input_shape=(TIME_STEPS, X_train_seq.shape[2])),
        Dropout(0.2),
        Dense(8, activation='relu'),
        Dense(1)
    ])
    
    lstm_model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    
    early_stop = EarlyStopping(monitor='val_loss', patience=30, 
                               restore_best_weights=True, verbose=0)
    
    print("\nEntrenando LSTM...")
    history = lstm_model.fit(
        X_train_seq, y_train_seq,
        validation_data=(X_val_seq, y_val_seq),
        epochs=200,
        batch_size=2,
        callbacks=[early_stop],
        verbose=0
    )
    
    print(f"Entrenamiento completado: {len(history.history['loss'])} epocas")
    
    print(f"\nGenerando predicciones para {FORECAST_MONTHS} meses...")
    
    last_sequence = X_train_scaled[-TIME_STEPS:].copy()
    y_forecast_pred_lstm = []
    sales_history = list(y_train[-3:])
    
    for i in range(FORECAST_MONTHS):
        seq_input = last_sequence.reshape(1, TIME_STEPS, -1)
        pred_scaled = lstm_model.predict(seq_input, verbose=0)[0][0]
        pred = scaler_y.inverse_transform([[pred_scaled]])[0][0]
        y_forecast_pred_lstm.append(pred)
        
        sales_history.append(pred)
        
        if i < len(X_forecast) - 1:
            new_features = X_forecast_scaled[i+1].copy()
            
            lag2_idx = 4
            lag3_idx = 5
            
            if len(sales_history) >= 2:
                lag2_val = sales_history[-2]
                new_features[lag2_idx] = (lag2_val - scaler_y.mean_) / scaler_y.scale_
            if len(sales_history) >= 3:
                lag3_val = sales_history[-3]
                new_features[lag3_idx] = (lag3_val - scaler_y.mean_) / scaler_y.scale_
            
            last_sequence = np.vstack([last_sequence[1:], new_features])
    
    y_forecast_pred_lstm = np.array(y_forecast_pred_lstm)
    
    lstm_metrics = calculate_metrics(y_forecast_real, y_forecast_pred_lstm, "LSTM")
    lstm_success = True
else:
    print("\nDatos insuficientes para entrenar LSTM")
    lstm_success = False

# Comparacion
print("\n" + "="*80)
print("COMPARACION DE MODELOS")
print("="*80)

if lstm_success:
    comparison_df = pd.DataFrame({
        'Modelo': ['Regresion Lineal', 'LSTM'],
        'MAE ($)': [lr_metrics['MAE'], lstm_metrics['MAE']],
        'RMSE ($)': [lr_metrics['RMSE'], lstm_metrics['RMSE']],
        'MAPE (%)': [lr_metrics['MAPE'], lstm_metrics['MAPE']],
        'R2': [lr_metrics['R2'], lstm_metrics['R2']]
    })
    
    print("\n" + comparison_df.to_string(index=False))
    
    mae_improvement = ((lr_metrics['MAE'] - lstm_metrics['MAE']) / lr_metrics['MAE']) * 100
    
    print(f"\nResultado:")
    if mae_improvement > 0:
        print(f"LSTM es {mae_improvement:.2f}% mejor en MAE")
        winner = "LSTM"
    else:
        print(f"Regresion Lineal es {abs(mae_improvement):.2f}% mejor en MAE")
        winner = "Regresion Lineal"
else:
    winner = "Regresion Lineal"
    print(f"\nSolo Regresion Lineal disponible")

# Tabla detallada mes por mes
print("\n" + "="*80)
print("PREDICCIONES MES POR MES")
print("="*80)

detailed_results = []
for i, date in enumerate(dates_forecast):
    real = y_forecast_real[i]
    pred_lr = y_forecast_pred_lr[i]
    error_lr = real - pred_lr
    error_lr_pct = (error_lr / real) * 100
    
    row = {
        'Mes': pd.Timestamp(date).strftime('%Y-%m'),
        'Real ($)': real,
        'Pred RL ($)': pred_lr,
        'Error RL ($)': error_lr,
        'Error RL (%)': error_lr_pct
    }
    
    if lstm_success:
        pred_lstm = y_forecast_pred_lstm[i]
        error_lstm = real - pred_lstm
        error_lstm_pct = (error_lstm / real) * 100
        row['Pred LSTM ($)'] = pred_lstm
        row['Error LSTM ($)'] = error_lstm
        row['Error LSTM (%)'] = error_lstm_pct
    
    detailed_results.append(row)

detailed_df = pd.DataFrame(detailed_results)

print("\nTabla de predicciones:")
print("-" * 120)

if lstm_success:
    print(f"{'Mes':<10} {'Real':<12} {'Pred RL':<12} {'Error RL':<12} {'% Error':<10} {'Pred LSTM':<12} {'Error LSTM':<12} {'% Error':<10}")
else:
    print(f"{'Mes':<10} {'Real':<12} {'Pred RL':<12} {'Error RL':<12} {'% Error':<10}")
print("-" * 120)

for _, row in detailed_df.iterrows():
    if lstm_success:
        print(f"{row['Mes']:<10} ${row['Real ($)']:>10,.0f} ${row['Pred RL ($)']:>10,.0f} "
              f"${row['Error RL ($)']:>10,.0f} {row['Error RL (%)']:>8.2f}% "
              f"${row['Pred LSTM ($)']:>10,.0f} ${row['Error LSTM ($)']:>10,.0f} {row['Error LSTM (%)']:>8.2f}%")
    else:
        print(f"{row['Mes']:<10} ${row['Real ($)']:>10,.0f} ${row['Pred RL ($)']:>10,.0f} "
              f"${row['Error RL ($)']:>10,.0f} {row['Error RL (%)']:>8.2f}%")

print("-" * 120)

# Resumen estadistico
print("\nResumen estadistico de errores:")
print("-" * 80)
print(f"{'Metrica':<30} {'Regresion Lineal':<25} {'LSTM':<25}" if lstm_success else f"{'Metrica':<30} {'Regresion Lineal':<25}")
print("-" * 80)

abs_errors_lr = np.abs(detailed_df['Error RL ($)'].values)
print(f"{'Error Absoluto Promedio':<30} ${np.mean(abs_errors_lr):>12,.2f}", end="")
if lstm_success:
    abs_errors_lstm = np.abs(detailed_df['Error LSTM ($)'].values)
    print(f"          ${np.mean(abs_errors_lstm):>12,.2f}")
else:
    print()

print(f"{'Error Absoluto Maximo':<30} ${np.max(abs_errors_lr):>12,.2f}", end="")
if lstm_success:
    print(f"          ${np.max(abs_errors_lstm):>12,.2f}")
else:
    print()

print(f"{'Error Absoluto Minimo':<30} ${np.min(abs_errors_lr):>12,.2f}", end="")
if lstm_success:
    print(f"          ${np.min(abs_errors_lstm):>12,.2f}")
else:
    print()

print(f"{'Desviacion Estandar':<30} ${np.std(detailed_df['Error RL ($)'].values):>12,.2f}", end="")
if lstm_success:
    print(f"          ${np.std(detailed_df['Error LSTM ($)'].values):>12,.2f}")
else:
    print()

print("-" * 80)

best_month_lr = detailed_df.loc[abs_errors_lr.argmin(), 'Mes']
worst_month_lr = detailed_df.loc[abs_errors_lr.argmax(), 'Mes']

print(f"\nMejor prediccion RL: {best_month_lr} (Error: ${abs_errors_lr.min():,.0f})")
print(f"Peor prediccion RL: {worst_month_lr} (Error: ${abs_errors_lr.max():,.0f})")

if lstm_success:
    best_month_lstm = detailed_df.loc[abs_errors_lstm.argmin(), 'Mes']
    worst_month_lstm = detailed_df.loc[abs_errors_lstm.argmax(), 'Mes']
    print(f"\nMejor prediccion LSTM: {best_month_lstm} (Error: ${abs_errors_lstm.min():,.0f})")
    print(f"Peor prediccion LSTM: {worst_month_lstm} (Error: ${abs_errors_lstm.max():,.0f})")

# Visualizacion
print("\nGenerando graficos...")

fig = plt.figure(figsize=(20, 14))
gs = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

fig.suptitle(f'ANALISIS COMPARATIVO DE MODELOS - PREDICCION DE VENTAS MENSUALES', 
             fontsize=20, fontweight='bold', y=0.98)

# Grafico 1: Serie temporal completa
ax1 = fig.add_subplot(gs[0, :])

historical_dates = df_monthly_clean['Date'].values[:train_size]
historical_sales = df_monthly_clean['MonthlySales'].values[:train_size]

ax1.plot(historical_dates, historical_sales, 
         marker='o', label='Datos Historicos', 
         linewidth=2.5, markersize=6, color='#2E86AB', alpha=0.8)

ax1.plot(dates_forecast, y_forecast_real, 
         marker='o', label='Valores Reales', 
         linewidth=3, markersize=8, color='black', zorder=5)

ax1.plot(dates_forecast, y_forecast_pred_lr, 
         marker='s', label=f'Prediccion RL (MAE=${lr_metrics["MAE"]:,.0f})', 
         linewidth=2.5, markersize=7, linestyle='--', color='#FF6B6B', alpha=0.8)

if lstm_success:
    ax1.plot(dates_forecast, y_forecast_pred_lstm, 
             marker='^', label=f'Prediccion LSTM (MAE=${lstm_metrics["MAE"]:,.0f})', 
             linewidth=2.5, markersize=7, linestyle='--', color='#4ECDC4', alpha=0.8)

ax1.axvline(x=historical_dates[-1], color='red', linestyle=':', 
            linewidth=2.5, label='Inicio Forecast', alpha=0.7)

ax1.set_title('Serie Temporal Completa + Predicciones', 
              fontweight='bold', fontsize=14)
ax1.set_xlabel('Fecha', fontsize=12, fontweight='bold')
ax1.set_ylabel('Ventas Mensuales ($)', fontsize=12, fontweight='bold')
ax1.legend(loc='best', fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='x', rotation=45)

# Grafico 2: Comparacion detallada
ax2 = fig.add_subplot(gs[1, :2])

x_pos = np.arange(len(dates_forecast))
width = 0.25

bars1 = ax2.bar(x_pos - width, y_forecast_real, width, 
                label='Valores Reales', color='black', alpha=0.7, edgecolor='white')
bars2 = ax2.bar(x_pos, y_forecast_pred_lr, width, 
                label='Prediccion RL', color='#FF6B6B', alpha=0.7, edgecolor='white')

if lstm_success:
    bars3 = ax2.bar(x_pos + width, y_forecast_pred_lstm, width, 
                    label='Prediccion LSTM', color='#4ECDC4', alpha=0.7, edgecolor='white')

ax2.set_title('Comparacion Detallada - Periodo de Forecast', fontweight='bold', fontsize=13)
ax2.set_xlabel('Mes', fontsize=11, fontweight='bold')
ax2.set_ylabel('Ventas ($)', fontsize=11, fontweight='bold')
ax2.set_xticks(x_pos)
ax2.set_xticklabels([pd.Timestamp(d).strftime('%Y-%m') for d in dates_forecast], rotation=45, ha='right')
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3, axis='y')

for i, (bar, val) in enumerate(zip(bars1, y_forecast_real)):
    ax2.text(bar.get_x() + bar.get_width()/2., val,
            f'${val/1000:.0f}k', ha='center', va='bottom', 
            fontweight='bold', fontsize=8)

# Grafico 3: Tabla
ax3 = fig.add_subplot(gs[1, 2])
ax3.axis('tight')
ax3.axis('off')

table_data = [['Mes', 'Real', 'RL Pred', 'Error RL']]
if lstm_success:
    table_data[0].extend(['LSTM Pred', 'Error LSTM'])

for i, date in enumerate(dates_forecast):
    real = y_forecast_real[i]
    pred_lr = y_forecast_pred_lr[i]
    error_lr = abs(real - pred_lr)
    
    row = [
        pd.Timestamp(date).strftime('%Y-%m'),
        f'${real/1000:.1f}k',
        f'${pred_lr/1000:.1f}k',
        f'${error_lr/1000:.1f}k'
    ]
    
    if lstm_success:
        pred_lstm = y_forecast_pred_lstm[i]
        error_lstm = abs(real - pred_lstm)
        row.extend([
            f'${pred_lstm/1000:.1f}k',
            f'${error_lstm/1000:.1f}k'
        ])
    
    table_data.append(row)

table = ax3.table(cellText=table_data, cellLoc='center', loc='center',
                  colWidths=[0.15]*len(table_data[0]))
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

for i in range(len(table_data[0])):
    table[(0, i)].set_facecolor('#40466e')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax3.set_title('Resultados Detallados por Mes', fontweight='bold', fontsize=12, pad=20)

# Grafico 4: Errores
ax4 = fig.add_subplot(gs[2, 0])

errors_lr = np.abs(y_forecast_real - y_forecast_pred_lr)
months_labels = [pd.Timestamp(d).strftime('%b\n%Y') for d in dates_forecast]

ax4.plot(months_labels, errors_lr, marker='s', linewidth=2.5, 
         markersize=8, color='#FF6B6B', label='Error RL')

if lstm_success:
    errors_lstm = np.abs(y_forecast_real - y_forecast_pred_lstm)
    ax4.plot(months_labels, errors_lstm, marker='^', linewidth=2.5, 
             markersize=8, color='#4ECDC4', label='Error LSTM')

ax4.axhline(y=lr_metrics['MAE'], color='#FF6B6B', linestyle='--', 
            linewidth=1.5, alpha=0.5, label=f'MAE RL: ${lr_metrics["MAE"]:,.0f}')

if lstm_success:
    ax4.axhline(y=lstm_metrics['MAE'], color='#4ECDC4', linestyle='--', 
                linewidth=1.5, alpha=0.5, label=f'MAE LSTM: ${lstm_metrics["MAE"]:,.0f}')

ax4.set_title('Errores Absolutos por Mes', fontweight='bold', fontsize=12)
ax4.set_xlabel('Mes', fontsize=10)
ax4.set_ylabel('Error Absoluto ($)', fontsize=10)
ax4.legend(fontsize=9)
ax4.grid(True, alpha=0.3)

# Grafico 5: Scatter
ax5 = fig.add_subplot(gs[2, 1])

ax5.scatter(y_forecast_real, y_forecast_pred_lr, s=100, alpha=0.7, 
            c='#FF6B6B', edgecolors='black', linewidths=1.5, label='RL')

if lstm_success:
    ax5.scatter(y_forecast_real, y_forecast_pred_lstm, s=100, alpha=0.7, 
                c='#4ECDC4', edgecolors='black', linewidths=1.5, label='LSTM')

min_val = min(y_forecast_real.min(), y_forecast_pred_lr.min())
max_val = max(y_forecast_real.max(), y_forecast_pred_lr.max())
ax5.plot([min_val, max_val], [min_val, max_val], 
         'r--', linewidth=2, label='Prediccion Perfecta', alpha=0.7)

ax5.set_title('Real vs Prediccion', fontweight='bold', fontsize=12)
ax5.set_xlabel('Ventas Reales ($)', fontsize=10)
ax5.set_ylabel('Ventas Predichas ($)', fontsize=10)
ax5.legend(fontsize=9)
ax5.grid(True, alpha=0.3)

# Grafico 6: Resumen
ax6 = fig.add_subplot(gs[2, 2])
ax6.axis('off')

summary_text = f"""
RESUMEN DEL ANALISIS

Ganador: {winner}

Regresion Lineal:
  MAE: ${lr_metrics['MAE']:,.0f}
  RMSE: ${lr_metrics['RMSE']:,.0f}
  MAPE: {lr_metrics['MAPE']:.2f}%
  R2: {lr_metrics['R2']:.4f}
"""

if lstm_success:
    summary_text += f"""
LSTM:
  MAE: ${lstm_metrics['MAE']:,.0f}
  RMSE: ${lstm_metrics['RMSE']:,.0f}
  MAPE: {lstm_metrics['MAPE']:.2f}%
  R2: {lstm_metrics['R2']:.4f}

Diferencia:
  {abs(mae_improvement):.1f}% {"mejor" if mae_improvement > 0 else "peor"}
"""

ax6.text(0.1, 0.9, summary_text, fontsize=11, 
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.savefig('true_forecast_comparison.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "="*80)
print("ANALISIS COMPLETADO")
print("="*80)
print(f"\nResumen:")
print(f"Entrenamiento hasta: {pd.Timestamp(historical_dates[-1]).strftime('%Y-%m')}")
print(f"Predicciones: {FORECAST_MONTHS} meses")
print(f"Modelo ganador: {winner}")
print(f"\nArchivo generado: true_forecast_comparison.png")
print("="*80)