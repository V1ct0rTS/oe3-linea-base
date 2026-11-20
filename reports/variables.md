# Selección de variables

Generado por `uv run python -m oe3.exploratorio`.

> **Decisiones provisionales**: hay 11 días operativos de datos (11 completos) en el periodo de selección, hasta el 2026-11-17; el periodo de reporte de la línea base no interviene. Significancia α = 0.05 (ISO 50006; Anexo de la Circular 088 de 2023): una variable es significativa si lo es con errores de OLS y también con errores robustos a la autocorrelación (HAC).

| variable | hipótesis física | evidencia | decisión |
|---|---|---|---|
| hora | Rutina diaria: horario de los aires, ocupación e iluminación. | M0 (hora × tipo de día) explica el 87% de la varianza horaria (R² en la muestra). | incluida |
| tipo_dia | Laborable frente a sábado, domingo y festivo: cambia el horario de uso. | energía diaria media: laborable 246 kWh (6 días completos), no laborable (sábado, domingo y festivo) 198 kWh (5 días completos); diferencia de +48 kWh/día. | incluida |
| festivo | Un festivo se comporta como un domingo. | 1 días festivos en los datos; entra a través de tipo_dia. | incluida (a través de tipo_dia) |
| ventana_aires | Los aires funcionan en el horario establecido. | energía horaria media dentro de la ventana 13.1 kWh frente a 6.7 kWh fuera; es función de hora × tipo de día (una sola ventana por combinación), así que como efecto propio no se separa del perfil. | incluida como entrada de M2 |
| temp_c | Más calor exterior, más carga térmica de los aires. | coef. +0.22 kWh/°C en los residuos de M0 (IC95 OLS -0.18 a +0.62; p OLS 0.274, p HAC 0.380; n = 104); R² de temp_c sobre la hora = 0.64; VIF con punto_rocio_c = 1.04. | no identificable con los datos actuales |
| punto_rocio_c | Más humedad, más carga latente de los aires. | coef. +0.33 kWh/°C en los residuos de M0 (IC95 OLS -0.01 a +0.67; p OLS 0.060, p HAC 0.033; n = 104). | no identificable con los datos actuales |
| humedad relativa | Carga latente. | correlación de -0.89 con la temperatura | descartada (redundante con temp_c; la humedad entra como punto_rocio_c) |
| temperatura aparente | Sensación térmica. | se calcula a partir de temperatura, humedad y viento. | descartada (derivada) |
| variables eléctricas del medidor | Corriente, potencia, factor de potencia. | las mide el mismo medidor cuya energía se predice. | descartada (no exógenas: harían circular la línea base) |
| número de jóvenes | Ocupación. | constante durante el periodo. | descartada como variable (factor estático; un cambio dispara una revisión) |
