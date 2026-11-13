# Selección de variables

Generado por `uv run python -m oe3.exploratorio`.

> **Decisiones provisionales**: hay 8 días operativos de datos (6 completos). Significancia α = 0.05 (ISO 50006; Anexo de la Circular 088 de 2023): una variable es significativa si lo es con errores de OLS y también con errores robustos a la autocorrelación (HAC).

| variable | hipótesis física | evidencia | decisión |
|---|---|---|---|
| hora | Rutina diaria: horario de los aires, ocupación e iluminación. | M0 (hora × tipo de día) explica el 88% de la varianza horaria (R² en la muestra). | incluida |
| tipo_dia | Laborable frente a sábado, domingo y festivo: cambia el horario de uso. | energía diaria media: laborable 246 kWh (4 días completos), finde 194 kWh (2 días completos); diferencia de +53 kWh/día. | incluida |
| festivo | Un festivo se comporta como un domingo. | 0 días festivos en los datos; entra a través de tipo_dia. | no identificable con los datos actuales |
| ventana_aires | Los aires funcionan en el horario establecido. | energía horaria media dentro de la ventana 13.2 kWh frente a 7.0 kWh fuera; es función de hora × tipo de día (una sola ventana por combinación), así que como efecto propio no se separa del perfil. | incluida solo como interacción con el clima (M1, M2) |
| temp_c | Más calor exterior, más carga térmica de los aires. | coef. +0.26 kWh/°C en los residuos de M0 (IC95 OLS -0.02 a +0.55; p OLS 0.067, p HAC 0.002; n = 61); R² de temp_c sobre la hora = 0.62; VIF con punto_rocio_c = 1.01. | no identificable con los datos actuales |
| punto_rocio_c | Más humedad, más carga latente de los aires. | coef. +0.16 kWh/°C en los residuos de M0 (IC95 OLS -0.29 a +0.61; p OLS 0.482, p HAC 0.381; n = 61). | no identificable con los datos actuales |
| humedad relativa | Carga latente. | correlación de -0.93 con la temperatura | descartada (redundante con temp_c; la humedad entra como punto_rocio_c) |
| temperatura aparente | Sensación térmica. | se calcula a partir de temperatura, humedad y viento. | descartada (derivada) |
| variables eléctricas del medidor | Corriente, potencia, factor de potencia. | las mide el mismo medidor cuya energía se predice. | descartada (no exógenas: harían circular la línea base) |
| número de jóvenes | Ocupación. | constante durante el periodo. | descartada como variable (factor estático; un cambio dispara una revisión) |
