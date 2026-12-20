# ETHE data policy and preparation

The committed `data/dataset.txt` is a tiny demonstration corpus. It is not
sufficient for training a capable general-purpose language model.

## Prepare a corpus

1. Collect text only when its license/terms permit the intended use.
2. Keep source, license, collection date, language, and filtering notes in a
   separate provenance manifest. Do not put private or personal data in the corpus.
3. Normalize and deduplicate records.
4. Run the deterministic split tool:

   ```bash
   python -m training.data_pipeline --input data/dataset.txt --output-dir data/processed
   ```

5. Inspect the resulting counts and sample records before training.

The tool assigns each normalized unique record to one split using a stable
SHA-256 bucket: 80% train, 10% validation, 10% test. Duplicate records are
removed before splitting. It fails if any split is empty; it never silently
moves test data into training.

## Dataset requirements for future releases

- Record-level source provenance and license.
- Deduplication before split.
- Train/validation/test separation.
- Language and domain coverage reports.
- Documented personal-data and safety filtering.
- A held-out test set that is not used for hyperparameter selection.

Do not publish private, confidential, copyrighted, or personally identifying
text without a valid basis and appropriate permission.
