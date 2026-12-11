# Customer Support Ticket Classification with Label Studio

An end-to-end Data-Centric AI portfolio project demonstrating custom data annotation in **Label Studio** and baseline text classification in **Python**.

## Workflow
1. **Annotation Schema (`labeling_config.xml`):** Designed a 3-class text classification interface (`Billing`, `Technical Bug`, `Feature Request`).
2. **Data Labeling (`labeled_tickets.json`):** Annotated raw support tickets in Label Studio and exported in `JSON-MIN` format.
3. **Model Training (`train_model.py`):** Trained a TF-IDF + Logistic Regression classifier on the exported dataset.

## How to Run
```bash
pip install pandas scikit-learn
python train_model.py
