# Wetland Health Index Classifier — Project Report

> ⚠️ Note: All data used in this project is **synthetic** (artificially generated).
> It is inspired by patterns from the Ramsar Sites Information Service and WRI Aqueduct,
> but does not represent real wetland measurements. This project is for learning purposes only.

---

## EDA Insights

1. **Water quality is the strongest indicator of health:** Healthy wetlands have an average WQI of 53.9 compared to 33.0 for Degraded ones — a clear 20-point gap.

2. **Threat score separates classes well:** Healthy wetlands average a threat score of 44.1 vs 63.6 for Degraded — showing threat score is a powerful feature for classification.

3. **Larger wetlands tend to be healthier:** Healthy wetlands average 492 ha vs 383 ha for Degraded, suggesting size provides some natural resilience.

4. **Bangladesh and China show highest average threat scores**, driven by high agricultural runoff and urban pressure in their country profiles.

5. **Canada and Germany show the lowest threat scores**, reflecting lower drainage conversion and climate water stress in their profiles.

---

## Model Results

- **Baseline (Logistic Regression) Accuracy:** 87.8%
- **Random Forest Accuracy:** 85%
- **Top features:** Water Quality Index (31%), Threat Score (22%), Agricultural Runoff (12%)
- The model performs best on "At Risk" and "Healthy" classes (F1 = 0.87)
- "Degraded" class is harder to predict (F1 = 0.70) due to fewer training samples

### Confusion Matrix (Random Forest)
- Most Healthy wetlands correctly predicted ✅
- Some At Risk wetlands misclassified as Degraded
- Very few Healthy wetlands misclassified 

## Conclusions
*(To be filled in after Phase 8)*