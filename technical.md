Dokumentacja Techniczna: Implementacja Klasy  w Języku Python

Wprowadzenie

Niniejszy dokument stanowi szczegółową specyfikację techniczną i przewodnik implementacyjny dla klasy ReasoningBank w języku Python. Architektura ta bazuje na koncepcjach przedstawionych w pracy badawczej "ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory". ReasoningBank to zaawansowana rama pamięci dla agentów opartych na dużych modelach językowych (LLM), która destyluje uogólnione strategie rozumowania z samodzielnie ocenionych przez agenta doświadczeń – zarówno sukcesów, jak i porażek. Kluczowym aspektem architektury jest jej autonomia; system nie wymaga zewnętrznych, etykietowanych danych do oceny. Agent sam ocenia swoje działania, co umożliwia wdrożenie pętli uczenia w dynamicznych środowiskach, gdzie dane wzorcowe są niedostępne lub zbyt kosztowne do pozyskania. Fundamentalną korzyścią tego podejścia jest zdolność agenta do samodzielnej ewolucji, co pozwala mu na stopniową poprawę efektywności i skuteczności w miarę wykonywania kolejnych zadań. Fundamentem tej architektury są precyzyjnie zdefiniowane struktury danych, które zapewniają spójność i modularność całego systemu.

1. Podstawowe Struktury Danych

Strategiczne znaczenie klarownych i spójnych struktur danych jest nie do przecenienia – stanowią one fundament, na którym opiera się cała logika systemu ReasoningBank. Poprzez zdefiniowanie standardowych formatów dla jednostek wiedzy i zapisów doświadczeń, zapewniamy interoperacyjność i łatwość zarządzania pamięcią agenta.

1.1. Obiekt 

Obiekt MemoryItem jest atomową jednostką wiedzy w ReasoningBank. Reprezentuje on skondensowaną, użyteczną informację wyekstrahowaną z surowej trajektorii działania agenta. Zalecana implementacja w języku Python wykorzystuje dekorator @dataclass w celu zwięzłego zdefiniowania jego struktury.

Zgodnie ze schematem opisanym w pracy badawczej, MemoryItem składa się z trzech kluczowych atrybutów:

* title: str: Zwięzły, unikalny identyfikator podsumowujący daną strategię lub wzorzec rozumowania.
* description: str: Jednozdaniowe streszczenie, które precyzyjnie opisuje przeznaczenie danego elementu pamięci.
* content: str: Szczegółowy opis wniosków, logiki rozumowania lub konkretnych kroków operacyjnych, które agent powinien rozważyć w przyszłości.

Przykład implementacji w Pythonie:

from dataclasses import dataclass

@dataclass
class MemoryItem:
    """Reprezentuje pojedynczy, ustrukturyzowany element wiedzy w ReasoningBank."""
    title: str
    description: str
    content: str

# Przykład instancji obiektu
memory_example = MemoryItem(
    title="Strategia nawigacji w przypadku paginacji",
    description="Jak efektywnie przeglądać dane podzielone na wiele stron w celu znalezienia konkretnej informacji.",
    content="Zidentyfikuj elementy kontrolne paginacji (np. 'Następna strona', 'Wczytaj więcej'). Systematycznie przechodź przez kolejne strony, aż do znalezienia poszukiwanej informacji lub wyczerpania dostępnych danych. Unikaj nieskończonych pętli, stosując mechanizmy awaryjne."
)


1.2. Obiekt 

Struktura danych Trajectory (trajektoria) reprezentuje kompletne, surowe doświadczenie agenta podczas wykonywania jednego zadania. Jest to chronologiczny zapis sekwencji interakcji agenta ze środowiskiem.

Zgodnie z formalną definicją, trajektoria jest zapisem sekwencji obserwacji (o) i akcji (a) w czasie, od kroku zerowego do końcowego t: (o₀:t, a₀:t). W praktyce można ją zaimplementować jako listę krotek lub dedykowanych obiektów, gdzie każdy element reprezentuje jeden krok w interakcji.

2. Architektura Klasy 

Klasa ReasoningBank stanowi centralny komponent systemu, odpowiedzialny za zarządzanie całym cyklem życia pamięci agenta – od jej tworzenia i utrwalania, po efektywne wyszukiwanie i dostarczanie agentowi w odpowiednim momencie. Poniższa sekcja szczegółowo analizuje jej architekturę, począwszy od inicjalizacji, a skończywszy na kluczowych metodach operacyjnych, które realizują jej podstawowe funkcje.

2.1. Inicjalizacja ()

Konstruktor klasy ReasoningBank jest odpowiedzialny za jej wstępną konfigurację oraz załadowanie istniejącej bazy wiedzy. Powinien on przyjmować następujące argumenty:

* storage_path: str: Ścieżka do pliku w formacie JSON, który służy jako trwały magazyn. Wybór pliku JSON jest uzasadniony dla prostoty i łatwości inspekcji w początkowej fazie implementacji. W systemach produkcyjnych można rozważyć użycie wektorowej bazy danych w celu lepszej skalowalności i wydajności wyszukiwania.
* embedding_client: Instancja klienta usługi generującej wektory osadzeń (embeddings). W pracy badawczej wykorzystano model gemini-embedding-001 dostępny poprzez Vertex AI, ale architektura powinna być na tyle elastyczna, aby umożliwić integrację z innymi dostawcami.

Podczas inicjalizacji, konstruktor wykonuje następującą sekwencję operacji: 1) Weryfikuje ścieżkę do magazynu. 2) Wywołuje metodę load_from_disk() w celu hydratacji stanu pamięci. 3) W przypadku braku pliku, inicjalizuje pustą strukturę danych, gotową na przyjęcie nowych elementów.

2.2. Główne Metody

Poniżej opisano podstawowe metody, które implementują kluczowe funkcjonalności klasy ReasoningBank, tworząc spójny system do zarządzania wiedzą agenta.

2.2.1. Dodawanie i Utrwalanie Pamięci

Metody te odpowiadają za proces włączania nowej wiedzy do banku pamięci i jej trwałego zapisu.

* add_memory(self, item: MemoryItem, source_query: str):
  * Metoda ta implementuje kluczowy krok "konsolidacji" w pętli uczenia agenta. Jej zadaniem jest dodanie nowego elementu MemoryItem do wewnętrznego magazynu.
  * Kroki implementacji:
    1. Wykorzystaj embedding_client do wygenerowania wektora osadzeń dla source_query. Należy podkreślić, że wektor osadzeń jest generowany dla source_query, a nie dla zawartości MemoryItem. Umożliwia to późniejsze wyszukiwanie semantyczne na podstawie oryginalnej intencji zadania, a nie na podstawie wyabstrahowanej strategii.
    2. Zapisz obiekt MemoryItem wraz z powiązanym source_query i jego wektorem osadzeń w wewnętrznej strukturze danych klasy.
* save_to_disk(self):
  * Ta metoda odpowiada za serializację aktualnego stanu pamięci (wszystkich zapisanych MemoryItem i powiązanych metadanych) do pliku JSON zlokalizowanego pod storage_path. Powinna być wywoływana w celu utrwalenia zmian.
* load_from_disk(self):
  * Metoda pomocnicza, wywoływana w konstruktorze. Odpowiada za deserializację danych z pliku JSON i odtworzenie stanu pamięci w instancji klasy.

2.2.2. Wyszukiwanie Pamięci ()

Mechanizm wyszukiwania implementuje wzorzec "cache semantycznego", pozwalając agentowi na odnalezienie najbardziej relevantnych doświadczeń w kontekście nowego zadania.

* retrieve(self, query: str, top_k: int = 1) -> list[MemoryItem]:
  * Zadaniem tej metody jest znalezienie i zwrócenie top_k najbardziej pasujących elementów pamięci dla nowego zapytania query.
  * Kroki implementacji:
    1. Wygeneruj wektor osadzeń dla nowego query za pomocą embedding_client.
    2. Oblicz podobieństwo między wektorem zapytania a zapisanymi wektorami, używając metryki podobieństwa kosinusowego. Alternatywnie, można minimalizować odległość kosinusową (cosine distance).
    3. Zidentyfikuj top_k zapytań źródłowych o najwyższym stopniu podobieństwa.
    4. Zwróć listę obiektów MemoryItem powiązanych ze zidentyfikowanymi zapytaniami.

// Pseudokod dla metody retrieve
function retrieve(query, top_k):
    // Generuj wektor osadzeń dla bieżącego zapytania
    query_embedding = embedding_client.generate(query)
    
    similarities = []
    // Iteruj po wszystkich zapisanych elementach w magazynie pamięci
    for stored_item in self.memory_storage:
        // Oblicz podobieństwo kosinusowe
        similarity = cosine_similarity(query_embedding, stored_item.source_query_embedding)
        similarities.append((similarity, stored_item.memory_item))
    
    // Sortuj elementy malejąco według podobieństwa
    sorted_items = sort(similarities, by_similarity, descending=True)
    
    // Zwróć 'top_k' najlepszych elementów
    return first(sorted_items, top_k)


3. Zarządzanie Cyklem Życia Pamięci

ReasoningBank działa w zamkniętej pętli, która nieustannie przekształca surowe doświadczenia agenta w ustrukturyzowaną i użyteczną wiedzę. Ten cykl życia pamięci jest kluczowy dla zdolności agenta do samodoskonalenia. Poniższa sekcja przedstawia fundamentalne etapy tego procesu: od automatycznej oceny zakończonych zadań, po ekstrakcję z nich cennych wniosków. Pierwszym krokiem jest ocena wygenerowanej trajektorii.

3.1. Krok 1: Ocena Trajektorii (LLM-as-a-Judge)

Zanim surowe doświadczenie zostanie przekształcone w wiedzę, musi zostać automatycznie ocenione. W tym celu wykorzystuje się duży model językowy w roli sędziego (LLM-as-a-Judge), który klasyfikuje trajektorię jako zakończoną sukcesem lub porażką. Kluczowym aspektem tego podejścia jest autonomia; agent samodzielnie ocenia swoje działania, co pozwala uzyskać "zastępcze sygnały poprawności" (obtain proxy signals for the correctness) bez potrzeby dostępu do zewnętrznych danych wzorcowych. Ten krok jest krytyczny, ponieważ determinuje, która strategia ekstrakcji pamięci zostanie zastosowana.

Implementacja tego kroku wymaga stworzenia dedykowanej funkcji, która formatuje i wysyła zapytanie do LLM-sędziego. Poniższy szablon instrukcji systemowej może zostać użyty w tym celu.

Listing 1: Szablon promptu dla LLM-as-a-Judge

Jesteś ekspertem w ocenie wydajności agenta nawigującego po stronach internetowych. Agent ma za zadanie pomagać użytkownikowi w nawigacji po stronie w celu wykonania zadania. Biorąc pod uwagę intencję użytkownika, historię działań agenta, końcowy stan strony internetowej oraz odpowiedź agenta dla użytkownika, Twoim celem jest zdecydowanie, czy wykonanie zadania przez agenta zakończyło się sukcesem, czy nie.

Format odpowiedzi: Sformatuj swoją odpowiedź w dwóch liniach, jak pokazano poniżej: Myśli: <twoje przemyślenia i proces rozumowania> Status: "success" lub "failure"

3.2. Krok 2: Ekstrakcja Elementów Pamięci

Po ocenie trajektorii następuje proces ekstrakcji, czyli transformacji surowych danych w ustrukturyzowane obiekty MemoryItem. Strategia ekstrakcji jest celowo zróżnicowana w zależności od wyniku:

* Trajektorie zakończone sukcesem: Służą do walidacji i uogólnienia skutecznych strategii działania.
* Trajektorie zakończone porażką: Stanowią cenne źródło wiedzy, dostarczając "sygnałów kontrfaktycznych i informacji o pułapkach, które pomagają wyostrzyć zabezpieczenia" (supply counterfactual signals and pitfalls that help sharpen guardrails).

Ten proces jest realizowany przez funkcję, która wykorzystuje LLM do transformacji trajektorii w wiedzę. Podczas ekstrakcji, LLM jest instruowany, aby wygenerować maksymalnie trzy unikalne elementy pamięci, co zapobiega nadmiernej redundancji i zmusza do syntezy najważniejszych wniosków. Poniżej przedstawiono szablony promptów dla obu przypadków.

Listing 2: Szablon ekstrakcji dla trajektorii zakończonej sukcesem

Jesteś ekspertem w nawigacji internetowej. Otrzymasz zapytanie użytkownika oraz odpowiadającą mu trajektorię, która pokazuje, jak agent z powodzeniem wykonał zadanie.

Wytyczne: Musisz wyodrębnić i podsumować użyteczne wnioski w formacie elementów pamięci, opierając się na udanej trajektorii agenta. Celem podsumowanych elementów pamięci jest bycie pomocnym i możliwym do uogólnienia dla przyszłych, podobnych zadań.

Ważne uwagi:

* Najpierw musisz zastanowić się, dlaczego trajektoria zakończyła się sukcesem, a następnie podsumować wnioski.
* Możesz wyodrębnić maksymalnie 3 elementy pamięci z trajektorii.
* Nie wolno powtarzać podobnych lub pokrywających się elementów.
* Nie wspominaj o konkretnych stronach internetowych, zapytaniach ani treściach tekstowych; skup się na uogólnionych wnioskach.

Listing 3: Szablon ekstrakcji dla trajektorii zakończonej porażką

Jesteś ekspertem w nawigacji internetowej. Otrzymasz zapytanie użytkownika oraz odpowiadającą mu trajektorię, która pokazuje, jak agent próbował rozwiązać zadanie, ale mu się to nie udało.

Wytyczne: Musisz wyodrębnić i podsumować użyteczne wnioski w formacie elementów pamięci, opierając się na nieudanej trajektorii agenta. Celem podsumowanych elementów pamięci jest bycie pomocnym i możliwym do uogólnienia dla przyszłych, podobnych zadań.

Ważne uwagi:

* Najpierw musisz zastanowić się i przemyśleć, dlaczego trajektoria się nie powiodła, a następnie podsumować, jakie lekcje wyciągnąłeś lub jakie strategie można zastosować, aby zapobiec porażce w przyszłości.
* Możesz wyodrębnić maksymalnie 3 elementy pamięci z trajektorii.
* Nie wolno powtarzać podobnych lub pokrywających się elementów.
* Nie wspominaj o konkretnych stronach internetowych, zapytaniach ani treściach tekstowych; skup się na uogólnionych wnioskach.

4. Integracja z Pętlą Operacyjną Agenta

Posiadając w pełni funkcjonalną instancję klasy ReasoningBank, kluczowym krokiem jest jej integracja z głównym cyklem działania agenta LLM. Taka integracja przekształca agenta ze statycznego wykonawcy poleceń w system zdolny do samodoskonalenia, który z każdym kolejnym zadaniem staje się coraz bardziej kompetentny. Poniżej przedstawiono szczegółowy przepływ pracy opisujący, jak wdrożyć tę pętlę uczenia.

4.1. Przepływ Pracy Krok po Kroku

Integracja ReasoningBank z agentem odbywa się w ramach zamkniętej pętli, która realizuje cykl uczenia się na podstawie doświadczeń.

1. Otrzymanie zadania: Cykl rozpoczyna się, gdy agent otrzymuje nowe zapytanie (query) od użytkownika.
2. Wyszukanie w pamięci: Zanim agent podejmie jakiekolwiek działanie, odpytuje bank pamięci, wywołując metodę reasoning_bank.retrieve(query). Celem jest znalezienie historycznych doświadczeń, które są semantycznie podobne do bieżącego zadania.
3. Wzmocnienie Kontekstu: Zwrócone obiekty MemoryItem są formatowane i wstrzykiwane bezpośrednio do promptu systemowego agenta. Agent jest instruowany, jak korzystać z tej dodatkowej wiedzy za pomocą następującego polecenia:
4. Wykonanie zadania: Agent, wzmocniony odzyskaną wiedzą, przystępuje do wykonania zadania. W wyniku jego interakcji ze środowiskiem powstaje nowa trajektoria (Trajectory).
5. Ocena i Ekstrakcja: Po zakończeniu zadania (sukcesem, porażką lub osiągnięciem limitu kroków), nowo wygenerowana trajektoria jest poddawana ocenie (zgodnie z sekcją 3.1), a następnie ustrukturyzowane elementy pamięci (MemoryItem) są z niej ekstrahowane (zgodnie z sekcją 3.2). Do oceny zadania musi być wykorzystany silny model, dlatego powinna być możliwość odrębnej konfiguracji dla modelu do Oceny i Ekstrakcji.
6. Konsolidacja Pamięci: Nowo utworzone MemoryItems są dodawane do banku pamięci za pomocą metody reasoning_bank.add_memory(new_item, original_query). Ten krok zamyka pętlę uczenia, wzbogacając bazę wiedzy agenta o najnowsze doświadczenia i przygotowując go na przyszłe wyzwania.

5. Funkcjonalność Zaawansowana: Memory-aware Test-Time Scaling (MaTTS)

Memory-aware Test-Time Scaling (MaTTS) to zaawansowana technika synergii między pamięcią a skalowaniem obliczeń w czasie inferencji. MaTTS świadomie inwestuje dodatkowe zasoby obliczeniowe w czasie inferencji (trade-off koszt/czas vs. jakość danych), aby wygenerować bogatsze doświadczenia. Ta inwestycja zwraca się w postaci tworzenia bardziej ogólnych i odpornych elementów pamięci, co przyspiesza krzywą uczenia się agenta w długim terminie. Poniżej przedstawiono dwa warianty implementacyjne tej techniki.

5.1. Skalowanie Równoległe (Parallel Scaling)

Strategia skalowania równoległego polega na jednoczesnym generowaniu wielu (N) niezależnych trajektorii dla tego samego zapytania.

Kluczową koncepcją jest tu "self-contrast" – po wygenerowaniu trajektorii są one ze sobą porównywane przez LLM, co pozwala "zidentyfikować spójne wzorce rozumowania, jednocześnie odfiltrowując fałszywe rozwiązania" (identify consistent reasoning patterns while filtering out spurious solutions). Wynik tego procesu – bardziej zwalidowane i uogólnione MemoryItems – jest następnie dodawany do głównego banku pamięci, co bezpośrednio podnosi jakość wiedzy dostępnej dla przyszłych zapytań w standardowej pętli operacyjnej (opisanej w sekcji 4).

Listing 4: Szablon promptu dla skalowania równoległego (self-contrast)

Jesteś ekspertem w nawigacji internetowej. Otrzymasz zapytanie użytkownika i wiele trajektorii pokazujących, jak agent próbował wykonać zadanie. Niektóre trajektorie mogą być udane, a inne nie.

Wytyczne: Twoim celem jest porównanie i skontrastowanie tych trajektorii w celu zidentyfikowania najbardziej użytecznych i możliwych do uogólnienia strategii jako elementów pamięci. Zastosuj rozumowanie typu "self-contrast":

* Zidentyfikuj wzorce i strategie, które konsekwentnie prowadziły do sukcesu.
* Zidentyfikuj błędy lub nieefektywności z nieudanych trajektorii i sformułuj strategie zapobiegawcze.
* Preferuj strategie, które można uogólnić poza konkretne strony czy dokładne sformułowania.

5.2. Skalowanie Sekwencyjne (Sequential Scaling)

Strategia skalowania sekwencyjnego opiera się na zasadzie iteracyjnego doskonalenia ("self-refinement"). Zamiast generować wiele trajektorii od zera, agent najpierw wykonuje zadanie raz, a następnie wielokrotnie analizuje i poprawia swoją własną, pojedynczą trajektorię.

W tym procesie niezwykle cenne sygnały do tworzenia pamięci pochodzą z notatek pośrednich, refleksji i korekt generowanych przez agenta na każdym etapie samodoskonalenia. Te zapisy "myślenia na głos" i korygowania własnych błędów stanowią bogate źródło wiedzy o procesie rozwiązywania problemów.

Listing 5: Szablon promptu dla skalowania sekwencyjnego (self-refinement)

Instrukcja pierwszej weryfikacji: Ważne: Dokładnie przeanalizujmy poprzednią trajektorię, w tym Twoje kroki rozumowania i podjęte działania. Zwróć szczególną uwagę na to, czy użyłeś prawidłowych elementów na stronie i czy Twoja odpowiedź odnosi się do zapytania użytkownika. Jeśli znajdziesz niespójności, popraw je. Jeśli wszystko wydaje się poprawne, potwierdź swoją ostateczną odpowiedź.

Instrukcja kolejnej weryfikacji: Sprawdźmy jeszcze raz.

6. Podsumowanie i Wymagania

Przedstawiona dokumentacja techniczna określa architekturę i logikę implementacji klasy ReasoningBank – systemu pamięci, który przekształca pasywnego agenta LLM w dynamiczny, uczący się system. Poprzez cykliczne przetwarzanie doświadczeń – od oceny, przez ekstrakcję, aż po ponowne wykorzystanie wiedzy – przedstawiona architektura pozwala na stworzenie agenta, który samodzielnie ewoluuje i staje się bardziej efektywny z każdym wykonanym zadaniem. Poniżej znajduje się lista kluczowych zależności wymaganych do pełnej implementacji.

6.1. Zależności i Konfiguracja

Do pełnej implementacji systemu ReasoningBank zgodnie z opisaną specyfikacją wymagane są następujące komponenty programistyczne i usługi zewnętrzne.

