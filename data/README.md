# Data

**Source:** UCI Machine Learning Repository — Bank Marketing Data Set
<https://archive.ics.uci.edu/dataset/222/bank+marketing>

**Citation:** Moro, S., Rita, P., & Cortez, P. (2014). *A data-driven approach to predict
the success of bank telemarketing.* Decision Support Systems, 62, 22–31.

The notebook downloads `bank-additional-full.csv` (41,188 rows × 20 features + target)
automatically on first run. The file is git-ignored so it isn't committed to the repository.

## Important caveat — `duration`

The UCI dataset documentation warns that the `duration` attribute (call length in seconds)
**leaks the target** — duration is unknown before a call is placed and is essentially zero
when `y = "no"`. We **drop `duration`** before modeling to keep the task realistic.
