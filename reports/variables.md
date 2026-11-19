# Selección de variables

Generado por `uv run python -m oe3.exploratorio`.

> **Decisiones provisionales**: hay 5 días operativos de datos (5 completos) en el periodo de selección, hasta el 2026-11-11; el periodo de reporte de la línea base no interviene. Significancia α = 0.05 (ISO 50006; Anexo de la Circular 088 de 2023): una variable es significativa si lo es con errores de OLS y también con errores robustos a la autocorrelación (HAC).

| variable | hipótesis física | evidencia | decisión |
|---|---|---|---|
| hora | Rutina diaria: horario de los aires, ocupación e iluminación. | M0 (hora × tipo de día) explica el 91% de la varianza horaria (R² en la muestra). | incluida |
| tipo_dia | Laborable frente a sábado, domingo y festivo: cambia el horario de uso. | energía diaria media: laborable 246 kWh (3 días completos), finde 194 kWh (2 días completos); diferencia de +52 kWh/día. | incluida |
| festivo | Un festivo se comporta como un domingo. | 0 días festivos en los datos; entra a través de tipo_dia. | no identificable con los datos actuales |
| ventana_aires | Los aires funcionan en el horario establecido. | energía horaria media dentro de la ventana 13.0 kWh frente a 6.7 kWh fuera; es función de hora × tipo de día (una sola ventana por combinación), así que como efecto propio no se separa del perfil. | incluida como entrada de M2 (la línea base no usa clima) |
| temp_c | Más calor exterior, más carga térmica de los aires. | coef. +0.28 kWh/°C en los residuos de M0 (IC95 OLS -0.27 a +0.83; p OLS 0.311, p HAC 0.024; n = 47); R² de temp_c sobre la hora = 0.62; VIF con punto_rocio_c = 1.02. | no identificable con los datos actuales |
| punto_rocio_c | Más humedad, más carga latente de los aires. | coef. +1.39 kWh/°C en los residuos de M0 (IC95 OLS +0.16 a +2.63; p OLS 0.028, p HAC 0.002; n = 47). | significativa en este periodo, pero la línea base excluye el clima (modelos.usar_clima = false): revisar la decisión |
| humedad relativa | Carga latente. | correlación de -0.93 con la temperatura | descartada (redundante con temp_c; la humedad entra como punto_rocio_c) |
| temperatura aparente | Sensación térmica. | se calcula a partir de temperatura, humedad y viento. | descartada (derivada) |
| variables eléctricas del medidor | Corriente, potencia, factor de potencia. | las mide el mismo medidor cuya energía se predice. | descartada (no exógenas: harían circular la línea base) |
| número de jóvenes | Ocupación. | constante durante el periodo. | descartada como variable (factor estático; un cambio dispara una revisión) |
