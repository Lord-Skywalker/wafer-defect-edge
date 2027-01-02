# Wafer defect investigation guide

**Root cause remains unconfirmed.** Confidence describes the predicted pattern. A CAM highlights model evidence and cannot identify the responsible process step.

Start with the original die map. Exclude background and compare wafers of similar geometry. Verify lot identity before grouping records. The C++ fixture runner uses a placeholder lot ID (`LOT-0001`).

WM-811K lacks the linked tool, inspection and retest records needed for these checks. Record missing evidence as unavailable. The questions below guide investigation and do not determine wafer disposition.

## How to use this guide

From the repository root in WSL2, print notes for the first line of a C++ telemetry file with

```bash
~/wafer-venv/bin/python scripts/generate_investigation_report.py telemetry.jsonl --line 1
```

Omit the file to print the full guide. Edit `config/defect_knowledge.json` to update the entries.

## none

**Could a small cluster be hidden among scattered failures?**

Count failing dies on the original map. Compare yield and local clusters with similar wafers, even when confidence is high.

A recurring cluster or unusual yield warrants review. This label does not guarantee zero failing dies.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Edge-Ring

**Could edge etch variation explain the ring?**

Compare failure rates in the outer band and interior. Overlay any available post-etch depth or critical dimension measurements.

Look for a matching radial deviation on affected wafers and its absence on comparable wafers from another chamber.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Edge-Loc

**Does the affected edge sector coincide with a handling contact?**

Align maps by notch using verified orientation records. Compare the affected sector with edge inspection images and handler contact locations.

Repeated marks at the same contact location support a handling investigation. Without orientation data, leave the angular match unresolved.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Center

**Is a center-to-edge film thickness difference plausible?**

Compare the fraction of failed dies near the center with surrounding bands. Check deposition thickness profiles for the same wafers.

Compare the central thickness deviation with unaffected wafers of the same product. A similar profile on both weakens this explanation.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Loc

**Does the local cluster coincide with a physical anomaly?**

Register the cluster coordinates against inline inspection maps. Compare the same region on other wafers.

A matching inspection site is a candidate for microscopy. Repeated failures at one test site also warrant a probe check.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Scratch

**Could handling have left a physical scratch?**

Trace the line on the original map. Compare optical inspection images before and after suspected handling steps.

Look for a surface mark matching the line and identify when it first appeared. A line of electrical failures alone cannot establish abrasion.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Random

**Could intermittent probe contact account for scattered failures?**

Group failures by probe site and test bin. Compare first-pass results with existing retest records.

Recovery concentrated at one probe site supports a contact check. Persistent failures at the same dies warrant physical inspection.

Background reading — [Process Optimization to Improve Known-Good-Die (KGD) Test Accuracy and Wafer Final Yield, CS MANTECH, GaAs case study](https://csmantech.org/wp-content/acfrcwduploads/field_5e8cddf5ddd10/post_2969/10.4_057.pdf)

## Donut

**Does a film thickness deviation follow the failed annulus?**

Compute failures per tested die in concentric bands. Compare the peak radius with radial film measurements.

Check for a matching peak between the center and rim across affected wafers. Raw counts can rise simply because a band contains more dies.

Background reading — [Dong, Chen & Wang, Wafer yield prediction using derived spatial variables, introduction](https://doi.org/10.1002/qre.2192)

## Near-full

**Could a shared test setup issue mimic widespread die failure?**

Verify the test program revision, dominant failing bin and tester logs. Compare a known-good reference and any independent retest.

If the reference also fails, investigate the setup. If only affected wafers fail across testers, compare their process histories.

Background reading — [Process Optimization to Improve Known-Good-Die (KGD) Test Accuracy and Wafer Final Yield, CS MANTECH, GaAs case study](https://csmantech.org/wp-content/acfrcwduploads/field_5e8cddf5ddd10/post_2969/10.4_057.pdf)

## Evidence limits

Dong et al. discuss clustering, deposition zones, edge etching and handling scratches. The GaAs study documents test-related false failures. The pattern-specific checks are proposed applications of those examples. Neither paper validates a causal mapping for these WM-811K predictions.
