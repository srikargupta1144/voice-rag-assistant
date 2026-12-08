# Data sources

All sample documents in this repository were written for this project. They describe two fictional companies, Acme Mutual Insurance Company and Kova Bank, and contain no real customer data, no real product terms and no names of real people. Phone numbers use the reserved 555-01xx range and web addresses use the reserved `.example` domain. Any resemblance to a real insurer's or bank's terms is coincidental and only reflects common industry vocabulary.

| File in `data/docs` | Format | Content | Origin |
| --- | --- | --- | --- |
| `acme_home_insurance_policy.pdf` | PDF, 7 pages | Fictional homeowners policy: coverages A to D, exclusions, deductibles, payments and cancellation, discounts | Written for this project; rendered from `data/pdf_sources/acme_home_insurance_policy.md` by `scripts/make_sample_pdfs.py` |
| `kova_rewards_card_terms.pdf` | PDF, 4 pages | Fictional credit card pricing: rewards, APRs, fees, payments and grace period | Written for this project; rendered from `data/pdf_sources/kova_rewards_card_terms.md` |
| `acme_claims_guide.md` | Markdown | Fictional claims process: reporting, emergency repairs, documents, adjuster, payment, appraisal | Written for this project |
| `kova_bank_account_faq.md` | Markdown | Fictional bank account FAQ: opening, fees, overdraft, savings rate, wires, mobile deposit, lost cards, closing | Written for this project |
| `kova_privacy_notice.txt` | Plain text | Fictional privacy notice: data collected, sharing, choices, retention, rights | Written for this project |

The golden question set in `eval/questions.jsonl` (30 answerable and 5 unanswerable questions) was written against these documents, with each answerable question labelled by source file, page (for PDFs) and a key phrase from the passage that answers it.

## Test documents for the Knowledge base

Two more documents are used only to test adding and deleting documents from the web page. They are synthetic and were written for this project, like the sample documents, and describe the same two fictional companies. They are kept in `eval/added_docs/`, not in `data/docs`, so they are not part of the committed index; the functional test uploads them to a temporary copy.

| File in `eval/added_docs` | Format | Content | Origin |
| --- | --- | --- | --- |
| `kova_travel_cover.md` | Markdown | Fictional single-trip travel insurance from Kova: who can buy it, price, trip cancellation, medical cover abroad, baggage, flight delays, exclusions, claims | Written for this project |
| `acme_bicycle_insurance.pdf` | PDF, 6 pages | Fictional bicycle and electric bicycle policy from Acme Mutual: eligible bicycles, theft, accidental damage, excess and premium, cyclist liability, claims | Written for this project; rendered from `eval/added_docs/pdf_sources/acme_bicycle_insurance.md` |

The second golden set, `eval/questions_added_docs.jsonl` (16 answerable and 3 not answerable questions), was written against these two documents and labelled in the same way as the main set. Its baseline is in `eval/baseline_added_docs.json`.

Documents that a user uploads through the Knowledge base are saved in `data/uploads/`, which is not in git. They are the user's own files and are not part of this repository's data.

## License

The sample documents, the added test documents and the question sets are released under the same MIT license as the code, so they can be reused freely.

## Models (downloaded, not committed)

| Model | Source | License |
| --- | --- | --- |
| BAAI/bge-small-en-v1.5 (embeddings) | Hugging Face | MIT |
| cross-encoder/ms-marco-MiniLM-L-6-v2 (re-ranker) | Hugging Face | Apache 2.0 |
| Systran/faster-whisper-small (speech-to-text) | Hugging Face | MIT |
| rhasspy/piper-voices en_US-lessac-medium (text-to-speech) | Hugging Face | See the voice's MODEL_CARD in the piper-voices repository; check the training dataset's terms before any commercial use |
| llama3.2:3b (LLM, through Ollama) | Ollama library | Llama 3.2 Community License |
