# Translation: virtual screening and DFT checks

Code: `screen.py`, `dft.py`. Settings: `config.SCREEN`, `config.DFT`.

- **Screening.** A trained model scores candidate probe molecules inserted into a reference device record (`data/screening/` holds an example) and ranks them per task (`screen --top`).
- **DFT.** `dft` writes host-guest configurations (e.g. a cyclodextrin host with a PFAS guest) for the leading candidates, ready for a DFT code.

## Takeaways used downstream

- Screening keeps the rest of the device fixed and varies the probe, so ranks compare probes under the same device and conditions.
- Leading candidates go to DFT host-guest checks before fabrication.
