"""Estrae i nominativi degli ispettori dai rapporti di ispezione bancaria."""

import argparse
import csv
import json
import re
import sys
from pathlib import Path

INPUT_CSV = Path(__file__).resolve().with_name("03_document_metadata.csv")
MODEL_NAME = "google/gemma-4-26B-A4B-it"
BATCH_SIZE = 96
EXCERPT_CHARS = 4_000
REPORT_TYPE = "ispezione_rapporto"
INSPECTOR_FIELDS = ("nome", "cognome", "evidenza", "qualifica")

SYSTEM_PROMPT = """Estrai i nominativi delle persone che hanno effettivamente condotto l'ispezione
bancaria descritta nel rapporto. Usa solo il testo fornito, che può contenere
l'inizio e la fine del documento con una parte centrale omessa.

Cerca indicazioni esplicite su chi ha svolto la visita o gli accertamenti,
oppure la firma attribuibile a chi riferisce di averli eseguiti. Una lettera
di trasmissione può identificare l'ispettore anche se è firmata da altri.
Escludi i destinatari, chi ha solo disposto l'ispezione o trasmesso il rapporto,
gli esponenti della banca ispezionata e i firmatari di eventuali allegati.
Se più persone hanno effettivamente condotto l'ispezione, includile tutte.

Separa il nome di battesimo (nome) dal cognome, anche se nel testo il cognome
precede il nome. Mantieni la grafia del testo, comprese eventuali iniziali e
particelle del cognome, senza titoli o qualifiche. Usa null per il nome se è
leggibile solo il cognome. Non completare né correggere i nominativi.
Non ripetere la stessa persona se compare più volte.

Per "evidenza", copia un breve passaggio continuo che contiene il nominativo
e mostra che la persona ha svolto l'ispezione. Usa le parole e la punteggiatura
del testo, senza aggiungere virgolette o puntini di sospensione.
Per "qualifica", riporta la carica o funzione professionale attribuita
all'ispettore nello stesso passaggio, ad esempio "Capo Ufficio" o "Ispettore".
Escludi gli appellativi e i titoli onorifici. Usa null se la qualifica non è
indicata esplicitamente.

Se nessun nominativo è attribuibile con chiarezza a chi ha svolto l'ispezione,
restituisci [].

Restituisci solo un array JSON, ad esempio:
[{"nome": "Mario", "cognome": "Rossi", "evidenza": "la visita effettuata dall'Ispettore Mario Rossi", "qualifica": "Ispettore"}]
"""


def report_excerpts(text):
    text = text.strip()
    if len(text) <= 2 * EXCERPT_CHARS:
        return (text,)
    return (text[:EXCERPT_CHARS], text[-EXCERPT_CHARS:])


def report_messages(excerpts):
    if len(excerpts) == 1:
        content = f"Testo del rapporto:\n\n{excerpts[0]}"
    else:
        start, end = excerpts
        content = f"Inizio del rapporto:\n\n{start}\n\nFine del rapporto:\n\n{end}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": content},
    ]


def decode_inspector_items(response):
    decoder = json.JSONDecoder()
    fenced_blocks = re.findall(
        r"```(?:json)?\s*(.*?)```", response, re.DOTALL | re.IGNORECASE
    )
    for candidate in (*fenced_blocks, response):
        for start in re.finditer(r"\[\s*(?=[{\]])", candidate):
            try:
                # Read one array even if the model adds text beyond its closing bracket.
                items, _ = decoder.raw_decode(candidate, start.start())
            except json.JSONDecodeError:
                continue
            if all(
                isinstance(item, dict)
                and all(
                    field in item and (item[field] is None or isinstance(item[field], str))
                    for field in INSPECTOR_FIELDS
                )
                for item in items
            ):
                return items
    raise ValueError("nessun array JSON valido con nome, cognome, evidenza e qualifica")


def parse_inspectors(response, excerpts):
    items = decode_inspector_items(response)
    normalized_excerpts = [" ".join(excerpt.split()) for excerpt in excerpts]
    verified_inspectors = {}
    for item in items:
        given_name, surname, evidence, title = (
            " ".join((item[field] or "").split()) for field in INSPECTOR_FIELDS
        )
        if not surname or not evidence:
            continue

        evidence_pattern = re.compile(re.escape(evidence), re.IGNORECASE)
        for excerpt in normalized_excerpts:
            evidence_match = evidence_pattern.search(excerpt)
            if evidence_match:
                break
        else:
            continue
        evidence = evidence_match[0]

        given_pattern, surname_pattern = map(re.escape, (given_name, surname))
        name_pattern = surname_pattern
        if given_name:
            name_pattern = (
                rf"(?:{given_pattern} {surname_pattern}|"
                rf"{surname_pattern}(?: |,\s*){given_pattern})"
            )
        if not re.search(rf"(?<!\w){name_pattern}(?!\w)", evidence, re.IGNORECASE):
            continue

        title_match = None
        if title:
            title_match = re.search(rf"(?<!\w){re.escape(title)}(?!\w)", evidence, re.IGNORECASE)
        key = (given_name.casefold(), surname.casefold())
        verified_inspectors.setdefault(
            key,
            {
                "nome": given_name,
                "cognome": surname,
                "evidenza": evidence,
                "qualifica": title_match[0] if title_match else "",
            },
        )

    return list(verified_inspectors.values())


def load_reports(input_csv, input_dir=None):
    csv.field_size_limit(sys.maxsize)
    if input_dir is None:
        input_dir = input_csv.with_name("03_splitDoc")
    filenames = set()
    reports = {}
    with input_csv.open(encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        if not {"filename", "tipo"}.issubset(reader.fieldnames or []):
            raise ValueError("Il CSV di input deve contenere le colonne filename e tipo.")
        has_text_column = "text" in reader.fieldnames
        for row in reader:
            if row["tipo"] != REPORT_TYPE:
                continue
            filename = row["filename"]
            filenames.add(filename)
            if filename in reports:
                continue

            if has_text_column:
                text = row["text"] or ""
            else:
                path = input_dir / filename
                if not path.is_file():
                    continue
                try:
                    text = path.read_text(encoding="utf-8-sig")
                except (OSError, UnicodeError) as exc:
                    print(f"Errore di lettura per {filename}: {exc}", file=sys.stderr)
                    continue

            text = text.strip()
            if text and text != "File not found" and not text.startswith("Error reading file:"):
                reports[filename] = report_excerpts(text)

    print(
        f"Rapporti classificati: {len(filenames)}. Testi disponibili: {len(reports)}. "
        f"Testi mancanti o vuoti: {len(filenames) - len(reports)}."
    )
    return list(reports.items())


def extract_inspectors(reports):
    from tqdm import tqdm
    from vllm import LLM, SamplingParams

    llm = LLM(
        model=MODEL_NAME,
        trust_remote_code=True,
        dtype="bfloat16",
        gpu_memory_utilization=0.97,
        max_model_len=32768,
        enable_prefix_caching=True,
        enable_chunked_prefill=True,
        max_num_batched_tokens=65536,
        max_num_seqs=192,
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=768)

    for offset in tqdm(range(0, len(reports), BATCH_SIZE), desc="Estrazione ispettori"):
        batch = reports[offset : offset + BATCH_SIZE]
        outputs = llm.chat(
            messages=[report_messages(excerpts) for _, excerpts in batch],
            sampling_params=sampling_params,
            use_tqdm=False,
        )
        for (filename, excerpts), output in zip(batch, outputs, strict=True):
            response = output.outputs[0].text if output.outputs else ""
            try:
                inspectors = parse_inspectors(response, excerpts)
            except ValueError as exc:
                tqdm.write(f"Risposta del modello non valida per {filename}: {exc}", file=sys.stderr)
                inspectors = []
            for inspector in inspectors or [{}]:
                yield {"filename": filename, **inspector}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT_CSV, help="CSV dei metadati")
    parser.add_argument(
        "--input-dir", type=Path, help="cartella dei testi (predefinita: 03_splitDoc accanto al CSV)"
    )
    parser.add_argument("--output", type=Path, default=Path("ispettori_extraction.csv"))
    args = parser.parse_args()

    reports = load_reports(args.input, args.input_dir)
    records = list(extract_inspectors(reports)) if reports else []
    with args.output.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.DictWriter(
            output_file, fieldnames=("filename", *INSPECTOR_FIELDS)
        )
        writer.writeheader()
        writer.writerows(records)

    print(f"Salvate {len(records)} righe in {args.output}.")


if __name__ == "__main__":
    main()
