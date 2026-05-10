# AI-lerta v2 — Modelos Regionales de Dengue Colombia

Sistema de alerta temprana de dengue con modelos XGBoost independientes por region geografica.

## Mejoras sobre la version base (notebooks 05/06)

| Mejora | Detalle |
|--------|---------|
| Modelos por region | Un XGBoost por cada region IGAC: Caribe, Andina, Pacifico, Orinoquia, Amazonia |
| Fix data leakage | StandardScaler fitteado solo en train de cada region, aplicado a val y test |
| Umbral por region | Umbral optimo F2 calibrado independientemente por region |
| scale_pos_weight | Ajustado al desbalance real de cada region (no fijo en 5) |

**Referencia modelo base:** XGBoost global F2-test = 0.762 / AUC = 0.873

---

## Como usar en Google Colab

### Opcion A — Abrir directo desde GitHub (recomendado)

1. Ve a: `https://colab.research.google.com/github/TU_USUARIO/ailerta/blob/main/07_modelos_regionales.ipynb`
2. Haz clic en **Conectar** (esquina superior derecha)
3. Ve a **Entorno de ejecucion -> Ejecutar todo**

### Opcion B — Subir manualmente

1. Descarga `07_modelos_regionales.ipynb`
2. Ve a [colab.research.google.com](https://colab.research.google.com)
3. Archivo -> Subir cuaderno
4. Entorno de ejecucion -> Ejecutar todo

---

## Paso a paso para subir a GitHub

### Primera vez (configurar repo)

```bash
# 1. Crear repo en github.com (boton "New repository", nombre: ailerta)

# 2. Clonar en tu maquina local
git clone https://github.com/TU_USUARIO/ailerta.git
cd ailerta

# 3. Copiar el notebook a la carpeta
cp ruta/al/07_modelos_regionales.ipynb .

# 4. Subir
git add 07_modelos_regionales.ipynb README.md
git commit -m "Agrega modelo regional v2"
git push origin main
```

### Actualizar despues de cambios

```bash
git add 07_modelos_regionales.ipynb
git commit -m "Descripcion del cambio"
git push origin main
```

---

## Estructura de salidas

```
models/
  xgb_Caribe.json          <- Modelo XGBoost region Caribe
  xgb_Andina.json          <- Modelo XGBoost region Andina
  xgb_Pacifico.json        <- ...
  scaler_Caribe.pkl        <- StandardScaler fitteado en train de Caribe
  scaler_Andina.pkl        <- ...

results/
  resultados_test_regional.csv        <- Tabla F2/AUC/Recall/Precision por region
  confusion_matrices_regional.png     <- Matrices de confusion por region
  f2_auc_por_region.png               <- Barras comparativas vs baseline
  roc_curves_regional.png             <- Curvas ROC superpuestas
  feature_importance_regional.png     <- Top 15 features por region
```

---

## Regiones IGAC

| Region | Departamentos |
|--------|--------------|
| Caribe | Atlantico, Bolivar, Cesar, Cordoba, La Guajira, Magdalena, Sucre, San Andres |
| Andina | Antioquia, Boyaca, Caldas, Cundinamarca, Huila, N. Santander, Quindio, Risaralda, Santander, Tolima |
| Pacifico | Cauca, Choco, Narino, Valle del Cauca |
| Orinoquia | Arauca, Casanare, Meta, Vichada |
| Amazonia | Amazonas, Caqueta, Guainia, Guaviare, Putumayo, Vaupes |

---

## Proximos pasos sugeridos

1. Agregar variables ONI/ENSO (ya implementado en notebook base 05)
2. BiLSTM con atencion temporal por region
3. Ensemble: promediar probabilidades XGBoost regional + BiLSTM
4. Calibracion de probabilidades con `CalibratedClassifierCV`
