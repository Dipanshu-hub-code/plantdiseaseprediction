# Unified Training Report — PlantGuard AI

- **Architecture:** MobileNetV2 (38 classes, 224x224 RGB)
- **Total Selected Images:** 15200 (Splits: {'train': 12160, 'validation': 1520, 'test': 1520})
- **Sources:** {'PlantVillage': 9572, 'PlantSeg': 2461, 'PlantDoc': 2282, 'PlantPathology_FGVC7': 885}
- **Excluded:** {'exact_duplicate': 37, 'near_duplicate': 181, 'corrupted_or_too_small': 1, 'class_cap_reached': 28909}
- **Best Val Accuracy:** 92.17%
- **Test Accuracy:** 89.74% | **Precision:** 89.96% | **Recall:** 89.74% | **F1:** 89.75%
- **Source-Wise Test Accuracy:** {'PlantDoc': {'count': 224, 'accuracy': 0.692}, 'PlantPathology_FGVC7': {'count': 97, 'accuracy': 0.9485}, 'PlantSeg': {'count': 244, 'accuracy': 0.7131}, 'PlantVillage': {'count': 955, 'accuracy': 0.9874}}
