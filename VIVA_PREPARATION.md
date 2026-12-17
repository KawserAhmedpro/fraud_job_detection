# JobShield AI — Faculty Viva Preparation (30 Q&A)

1. **Why did you use Average Precision (PR-AUC) instead of Accuracy to rank models?**  
   EMSCAD is heavily imbalanced (`95.16%` legitimate vs. `4.84%` fraudulent). A `DummyClassifier` predicting majority class achieves `95.16%` accuracy with `0.00` Fraud F1 and `0.0484` AP; PR-AUC focuses directly on fraudulent-class precision-recall trade-offs.

2. **How did you prevent duplicate-posting data leakage?**  
   We found `330` cleaned exact duplicates and `921` multi-posting normalized `(title, description)` groups. We hashed normalized `(title, description)` with SHA-1 and used `StratifiedGroupKFold` for both the 80/20 holdout split and 5-fold CV, ensuring `0` group overlap.

3. **Did any duplicate groups have conflicting labels (`0` and `1`)?**  
   No. Phase 2 analysis confirmed `0` conflicting-label groups across all `15,413` unique content groups.

4. **How did you handle EMSCAD's `#URL_...#`, `#EMAIL_...#`, and `#PHONE_...#` placeholders?**  
   `ml/preprocessing.py` maps both EMSCAD hex placeholders and real-world URLs, emails, and phone numbers into shared canonical tokens (`tok_url`, `tok_email`, `tok_phone`) so live inputs and training text share identical representations.

5. **Why did you build separate Quick Scan and Detailed Scan pipelines?**  
   In EMSCAD, `has_company_logo == 0` has a `15.43%` fraud rate (`r = -0.2547`). Passing default `0` when a user pastes raw text in Quick Scan would falsely penalize every pasted circular. Quick Scan uses text-only features (`40,010`) to eliminate training-serving skew.

6. **Why didn't you apply SMOTE to handle the 19.65:1 class imbalance?**  
   SMOTE interpolates synthetic neighbors in `40,000+`-dimensional sparse TF-IDF space, distorting sparsity and inflating memory. Instead, we tested `class_weight="balanced"` vs. unweighted linear margins, Platt calibration, and precision-constrained thresholding.

7. **Why did unweighted `LinearSVC (C=1.0)` beat `class_weight="balanced"`?**  
   On 5-fold grouped CV, `C=1.0, class_weight=None` achieved higher mean AP (`0.8820` vs. `0.8799` Detailed; `0.8798` vs. `0.8723` Quick) and cleaner probability calibration when followed by threshold tuning.

8. **Why does `LinearSVC` need `CalibratedClassifierCV`, and how did you prevent calibration leakage?**  
   `LinearSVC` outputs raw hyperplane margins rather than calibrated probabilities. We wrapped it in 5-fold group-disjoint Platt sigmoid calibration (`CalibratedClassifierCV`), and during Phase 5 threshold tuning we used inner 3-fold group-disjoint splits inside each outer CV fold.

9. **How were the decision thresholds (`0.2985` Quick, `0.4002` Detailed) chosen?**  
   Strictly on calibrated development OOF predictions using `max_recall_prec_085` (maximizing fraud recall subject to `precision >= 0.85`), never touching the held-out test set.

10. **What Brier scores did calibration achieve?**  
    Dev OOF Brier scores: `0.01425` (Detailed) and `0.01375` (Quick); Held-out test Brier scores: `0.01272` (Detailed) and `0.01072` (Quick).

11. **Why is Quick Scan's held-out F1 (`0.8653`) slightly higher than Detailed Scan (`0.8173`)?**  
    Quick Scan's lower OOF-derived threshold (`0.2985` vs. `0.4002`) yielded higher recall (`0.8728` vs. `0.7630`) on test postings at `0.8580` precision, whereas Detailed Scan achieved slightly higher ROC-AUC (`0.9859` vs. `0.9852`) and precision (`0.8800`).

12. **How did you keep `MultinomialNB` compatible with `ColumnTransformer`?**  
    All text statistics (`char_len`, `word_count`, ratios, token counts) are non-negative and scaled with `MaxAbsScaler` (`[0, 1]`), while TF-IDF, missingness, binary flags, and `OneHotEncoder` outputs are strictly `>= 0`.

13. **Why did you avoid `RandomForest` densification?**  
    Densifying `14,304 × 45,626` floats would consume ~`5.2 GB` per matrix. Keeping CSR sparse matrices throughout allows `RandomForest` (`n_jobs=2, max_depth=25`) and linear solvers to run within ~`565 MB` RAM.

14. **How do your local ML explanations work mathematically?**  
    `ml/explain.py` extracts the averaged weights $\bar{w}$ and intercept $\bar{b}$ across the 5 deployed base `LinearSVC` estimators and computes $c_j = x_j \cdot \bar{w}_j$ for active features, verified so $\sum c_j + \bar{b}$ matches the mean `decision_function` margin.

15. **How do you distinguish margin contributions from probabilities?**  
    Linear feature bars show hyperplane margin shifts (additive log-odds-like SVM units), whereas the circular gauge shows the Platt-sigmoid calibrated probability (`0–100%`). Both are labeled distinctly in the UI and API.

16. **How does phrase highlighting avoid XSS and overlapping spans?**  
    Backend `find_highlighted_phrases` sorts spans by absolute contribution and skips overlaps; React renders plain text nodes and `<mark>` elements without `dangerouslySetInnerHTML`.

17. **Why add a hybrid contextual rule engine if ML already gets ~90% AP?**  
    Professionally worded advance-fee or equipment-vendor scams often resemble legitimate corporate HR language statistically, receiving low ML probabilities (`~9.6%`). Contextual rules catch those explicit onboarding/payment red flags without altering ML probabilities.

18. **How do contextual rules avoid false positives on negated or post-hire policies?**  
    Rules evaluate sentence-by-sentence with negation/policy guards (e.g., `"never charge recruitment fees"`, `"equipment is provided free of charge"`, `"bank details are collected after hiring for payroll"`), verified to trigger `0` warnings.

19. **What did the aligned development OOF audit reveal about the rules on EMSCAD?**  
    Across `14,304` dev rows, high-severity rules had only `0.34%` false positives (`46/13,611`) and caught `5` historical scams (`TP=5`), shifting Quick `High concern` precision from `0.8508` to `0.7948`. Their value lies in modern scams absent from EMSCAD.

20. **How are ML predictions and Overall Safety Assessment kept independent?**  
    Backend computes ML `classification`, `risk_score`, and `risk_level` strictly from `fraud_probability >= threshold`, and separately computes `overall_assessment` (`High concern` / `Review recommended` / `Low concern`) plus explicit `disagreement_note` when they diverge.

21. **How does the backend ensure no training-serving skew?**  
    FastAPI imports `clean_record`, `explain_prediction`, and `detect_warning_indicators` directly from `ml/`, and loads the exact `.joblib` `Pipeline` (`ColumnTransformer` + `CalibratedClassifierCV`) persisted from Phase 6.

22. **How did you preserve existing SQLite records when adding `overall_assessment`?**  
    `init_db()` inspects `PRAGMA`/columns on startup and runs `ALTER TABLE prediction_records ADD COLUMN overall_assessment ...` plus a deterministic `UPDATE` backfill when upgrading legacy DBs.

23. **How do you prevent history/analytics from showing fake data or privacy leaks?**  
    `/api/analytics` queries only real `PredictionRecord` rows (returning `is_empty: true` when empty), `/api/predict` supports `save_history: false`, and logging omits raw user text.

24. **How do tests isolate database side effects?**  
    `tests/backend/test_api.py` overrides `get_db` with an isolated `tmp_path` SQLite database per test fixture, leaving `backend/jobshield.db` untouched.

25. **Why is `vite@^6.3.5` pinned instead of Vite 7?**  
    The Windows environment runs Node `v20.18.0`; Vite 6 supports `^20.0.0`, whereas Vite 7 and `chrome-devtools-mcp@1.16.0` require Node `20.19+` or `22.12+`.

26. **How fast is live inference per job posting?**  
    Batch held-out test latency is `0.67–0.72 ms/posting`; full single-request API latency (cleaning + TF-IDF + 5-fold calibration + XAI + highlights + 12 rules + SQLite commit) is typically ~`60–110 ms`.

27. **What happens if a user submits an empty, 5-char, or 50,000-char posting?**  
    Pydantic `PredictRequest` validates non-whitespace minimum (`20` chars) and maximum (`30,000` Quick / `15,000` Detailed fields), returning HTTP `422` cleanly.

28. **Is the Jupyter notebook consistent with the deployed model?**  
    Yes. `notebooks/01_emscad_eda_and_modeling.ipynb` imports the exact same `ml/` modules and displays the saved evaluation artifacts (`28` cells, `12` code cells executed with `0` errors).

29. **What are the main limitations of JobShield AI?**  
    Historical dataset bias (EMSCAD 2012–2014 English postings), statistical linear independence assumptions vs. deep contextual transformers, and inability to verify external employer domains/WHOIS live without external APIs.

30. **What future enhancements would you prioritize next?**  
    Fine-tuned compact transformers (e.g., DeBERTa-v3-small) with SHAP/Integrated Gradients, live domain/WHOIS age checks, and active-learning feedback loops with periodic recalibration.
