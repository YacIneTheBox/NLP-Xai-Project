# B1 - LIME on TF-IDF + Logistic Regression (LIAR)

**Agreement with the exact method.** On 10 test sentences, LIME (num_features=6, 2000 samples) finds on average 5.7 of the 6 words with the largest coefficient x TF-IDF contribution.

**Stability over 5 seeds.** On average 4.9 of the top 5 words are kept with 2000 samples and 4.8 with 500 samples (mean Jaccard 0.98 and 0.96). With fewer samples LIME is only slightly less stable, probably because the sentences are short.

**What the model looks at.** Many important words are function words (than, of, been) or names and topics (Obama, Clintons, China). This suggests the model relies on style and subject rather than on the truth of the claim. A faithful explanation does not mean the prediction is right: LIME also explains the errors convincingly.
