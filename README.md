# RAG-chattbot över Folksams bilförsäkringsvillkor

## Syfte
Chattboten hjälper en vanlig person att ta reda på vad som gäller i bilförsäkringen, till exempel
om man skulle krocka med någon. Jag tyckte att RAG passade bra för det här, eftersom svaren då utgår
från Folksams villkor i stället för modellens egen kunskap. Varje svar visar också vilka punkter i
villkoren det bygger på.

## Så fungerar det
```
PDF ──ingest/──► chunks.jsonl ──rag/index──► vektorer
                                                │
fråga ──► rag/retrieve (top-k) ──► rag/generate (LLM) ──► svar + källor
```

## Kom igång (Windows, conda)
```powershell
conda create -n assignmentEnv python=3.13   # bara första gången
conda activate assignmentEnv
pip install -r requirements.txt
copy .env.example .env        # fyll i din API-nyckel i .env
```

### Kör
```powershell
# PDF:en ligger redan som data\raw\S9173.pdf
python build_chunks.py                # ska ge 138 punkter och inga VARNING-rader
python -m app.cli                     # interaktiv chatt (första körningen laddar ned embedding-modellen)
python -m app.cli --k 6 --show-context "Vad gäller vid stöld?"
```

## Exempel
```
python -m app.cli "Hur länge kan jag få hyrbil?"
```
```
Enligt villkoren kan ersättning för hyrbil lämnas från och med den dag avbrottet inträffade och
under högst 65 dagar (Punkt 97). Hyrbilsersättningen lämnas för den tid som är rimlig för att
reparera bilen. Vid stöld lämnas dessutom ersättning för den tid fordonet varit borta, och om bilen
inte repareras eller återfinns lämnas ersättning för den tid som är rimlig för att skaffa annan
likvärdig bil (Punkt 97).

Vid maskin- och elektronikskada gäller hyrbilsförsäkringen upp till 7 dagar, max två gånger per år
(Punkt 97).

Folksam ersätter 75 procent av dygns- och kilometerkostnaden, och du betalar resterande 25 procent.
Vid skada utomlands betalar Folksam 100 procent (Punkt 97).

Källor:
 * Punkt 97: Hyrbilsförsäkring (ingår i Bilförsäkring Stor för personbil och lätt lastbil) (s. 21)  [likhet 0.88]
 * Punkt 97: Hyrbilsförsäkring (ingår i Bilförsäkring Stor för personbil och lätt lastbil) (s. 21)  [likhet 0.88]
   Punkt 87: Folksam Assistans – Hyrbil, flyg eller tåg (s. 20)  [likhet 0.87]
   Punkt 102: Hyrbilsförsäkring (ingår i Bilförsäkring Stor för personbil och lätt lastbil) – Självrisker (s. 22)  [likhet 0.86]
  (* = hänvisas till i svaret)
```

## Struktur
| Del | Ansvar |
|---|---|
| `config.py` | alla parametrar: chunkstorlek, embedding-modell, top_k, min_score, LLM |
| `build_chunks.py` | startar `ingest/` och sparar resultatet i `data/processed/` |
| `ingest/` | PDF → rensad text → chunkar med metadata (punkt, avsnitt, sida) |
| `rag/embeddings.py` | lokal embedding-modell (`multilingual-e5-small`) |
| `rag/index.py` | numpy-matris med cache på disk |
| `rag/retrieve.py` | cosinuslikhet, top-k, tröskel |
| `rag/generate.py` | prompt + anrop till Claude Haiku via Anthropics API |
| `rag/pipeline.py` | kopplar ihop sökningen med Haiku, `RAGPipeline.ask(fråga) -> Answer` |
| `app/cli.py` | terminalchatt |
| `data/overrides/punkt_2.md` | tabellen i punkt 2, manuellt återgiven rad för rad (kontrollerad mot PDF:en) |

## Val jag gjort
 **Ungefär en chunk per punkt:** ger exakta källhänvisningar.
 **Claude Haiku:** den är väldigt billig, och det behövs inte en kraftigare modell för det här projektet.
**Ingen vektordatabas:** en vanlig fil räcker för 159 chunks.

## Förbättringar
 **Boten skrev "vi" i stället för "Folksam".** Jag lade till en regel om det i systemprompten, och
  sedan skrev den "Folksam".
 **Frågor om krockar gav fel träffar.** Villkoren använder andra ord än "krocka", till exempel
  "trafikolycka". Om frågan innehåller "krock" läggs därför villkorens egna ord till i sökningen
  (`rag/pipeline.py`). Nu hittar den bland annat punkt 129, om att anmäla skadan till Folksam, och
  punkt 39 om vagnskadeförsäkringen.

## Begränsningar
 Chattboten minns inte tidigare frågor, så varje fråga måste innehålla hela sammanhanget.
 Andra vardagliga uttryck än "krock" kan ge sämre träffar.
 Den ger information om villkoren, inte bindande besked. Kontakta Folksam i enskilda fall.

## AI användning
Använde mig också lite av AI för vägledning och hjälp under detta projekt.

## Självutvärdering
 1. Själva kursen var väldigt mycket information tills man kom igång med kunskapskontrollen, vilket är 
 förståeligt också då det är mycket information som behövs gå igenom. Inga problem med det, men 
 jag underskattade faktiskt kunskapskontrollen. Höll på med VG-delen men allt började gå snett och jag
 bestämde mig att fokusera på G-delen istället då. Oavsett resultatet har det varit väldigt intressant
 och roligt att få kunna arbeta med detta.

 2. Som jag nämnde i första frågan skulle jag säga G då allt i vg-delen inte gick som det skulle.

 3. Nej faktiskt inte. Utöver det har du varit en grym lärare under hela kursen och jag har lärt
 mig en massa om AI, hur det är uppbyggd och hur allt hänger ihop. Kommer ta med mig denna kunskap
 för att fortsätta med att lära mig mer kring maskininlärning och AI.