import os
import textwrap

# Prompt di sistema per forzare il comportamento dell'LLM
prompt_prefix = "Focalizzati sul topic del progetto (Process Mining, dataset E-commerce) e fornisci dettagli " \
                "basandoti sul report process mining log. Non divagare e sii conciso formale ed analitico nelle risposte.\n"

def log_conversation(message, filename="LLM_conversation.txt"):
    """Salva ogni turno della conversazione nel file di log."""
    with open(filename, "a", encoding="utf-8") as f:
        f.write(message + "\n" + "-"*50 + "\n")

def analyze_process_mining_results(api_key_file="Api-Key-Groq.txt", log_path="process_mining_log.txt"):
    import importlib
    try:
        groq_module = importlib.import_module("groq")
        Groq = getattr(groq_module, "Groq")
    except Exception:
        print("Errore: il pacchetto 'groq' non è installato.")
        return

    # --- FASE 0: RESET DEI FILE DI REPORT E CONVERSAZIONE ---
    files_to_reset = ["LLM_conversation.txt"]
    for file in files_to_reset:
        with open(file, "w", encoding="utf-8") as f:
            f.write(f"=== NUOVA SESSIONE: {file.replace('.txt', '').upper()} ===\n\n")

    # Lettura API Key
    if not os.path.exists(api_key_file):
        print(f"Errore: Il file {api_key_file} non esiste.")
        return
    with open(api_key_file, "r", encoding="utf-8") as f:
        actual_api_key = f.read().strip() 

    client = Groq(api_key=actual_api_key)

    # Caricamento del contesto iniziale (Log di Process Mining)
    if not os.path.exists(log_path):
        print(f"Errore: Il file {log_path} non esiste.")
        return
    with open(log_path, "r", encoding="utf-8") as f:
        log_content = f.read()

    # Memoria del chatbot
    messages = [
        {"role": "system", "content": "Sei un esperto Senior in Process Mining. Rispondi in modo analitico basandoti sui dati forniti."},
        {"role": "user", "content": f"Analizza il seguente log e preparati a rispondere a domande specifiche:\n\n{log_content}"}
    ]

    print("--- Chatbot Real-Time Avviato (File resettati e Word-Wrap 80) ---")
    print("(Scrivi 'exit' per uscire)\n")

    while True:
        raw_input = input("Tu: ")
        
        if raw_input.lower() in ['exit', 'quit']:
            print("Chiusura sessione.")
            break

        full_user_input = prompt_prefix + raw_input
        messages.append({"role": "user", "content": full_user_input})
        log_conversation(f"UTENTE: {raw_input}")

        try:
            chat_completion = client.chat.completions.create(
                messages=messages,
                model="llama-3.3-70b-versatile",
                temperature=0.2,
            )
            
            ai_response = chat_completion.choices[0].message.content
            
            # --- LOGICA DI RITORNO A CAPO (WORD-WRAP) ---
            # replace_whitespace=False mantiene i paragrafi originali dell'AI
            wrapped_response = textwrap.fill(ai_response, width=80, replace_whitespace=False)
            
            print(f"\nAI:\n{wrapped_response}\n")
            
            # Aggiungiamo la risposta originale alla memoria per non confondere l'LLM, 
            # ma logghiamo quella formattata per leggibilità umana
            messages.append({"role": "assistant", "content": ai_response})
            log_conversation(f"AI:\n{wrapped_response}")

        except Exception as e:
            print(f"Errore API: {e}")
            break

if __name__ == "__main__":
    analyze_process_mining_results()