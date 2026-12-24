"""What the steps after the model must leave alone in text that isn't English.

The sentences are correct as they are; most were found damaged by 1.33.0."""
import pytest

from voiceio import guard
from voiceio.commands import CommandProcessor
from voiceio.config import Config
from voiceio.core.pipeline import Pipeline
from voiceio.postprocess import cleanup
from voiceio.vocabulary import NearMisses

CORRECT = [
    # "3." is "3rd"
    ("cs", "Sejdeme se 3. května v Praze."),
    ("sk", "Dnes je 24. decembra."),
    ("hr", "Živim na 2. katu."),
    ("sl", "Dobimo se 3. maja v Ljubljani."),
    ("da", "Vi ses den 3. maj i København."),
    ("fi", "Tänään on 24. joulukuuta."),
    ("et", "Kohtume 3. mail Tallinnas."),
    ("hu", "2026. december 24. van ma."),
    ("lv", "Tas notika 2025. gadā."),
    ("de", "Wir treffen uns am 3. und 4. Mai in Berlin."),
    ("pl", "W 2. połowie roku wracam do pracy."),
    # abbreviations
    ("pl", "Lubię owoce, np. jabłka i gruszki."),
    ("cs", "Mám rád ovoce, např. jablka a hrušky."),
    ("hu", "Szeretem a gyümölcsöt, pl. az almát és a körtét."),
    ("fi", "Pidän hedelmistä, esim. omenoista ja päärynöistä."),
    ("lt", "Tai įvyko 2025 m. gegužės mėnesį."),
    ("de", "Bitte bring Brot, Milch usw. mit nach Hause."),
    ("de", "Das ist z. B. ein guter Grund."),
    ("sv", "Vi ses kl. nio framför stationen."),
    ("fr", "M. le maire a répondu hier."),
    ("es", "La Sra. de la tienda me llamó."),
    ("pt", "Mora na Av. da Liberdade."),
    ("it", "Abbiamo comprato pane, latte, ecc. per la festa."),
    # the French space
    ("fr", "Comment ça va ?"),
    ("fr", "Attention ! Il y a un piège."),
    ("fr", "Voici la liste : du pain, du lait et des œufs."),
    ("fr", "Tu viens\u00a0? Oui."),
    ("auto", "Comment ça va ? Je suis là."),
    # English commands that are words
    ("sv", "Under en period bodde jag i Malmö."),
    ("hr", "Bio je to težak period za nas."),
    ("it", "Come previsto dal comma 2 dell'articolo 5, la domanda è valida."),
    ("fr", "Elle a un cancer du colon."),
    ("es", "El colon irritable es molesto."),
    ("auto", "Det var en svår period i mitt liv."),
    # "um" is "mind"
    ("hr", "Zdrav um je važniji od novca."),
    ("cs", "Má bystrý um a dobrou paměť."),
    # "ten" is "this"
    ("auto", "Ten dom jest bardzo ładny."),
    ("auto", "Ten slotte nog een vraag."),
    ("auto", "En period i april."),
    ("auto", "Eleven var sjuk i går."),
    ("auto", "Il colon è infiammato."),
    ("auto", "Comment ça va ?"),
    ("auto", "Comment ça va\u202f?"),
]


def _pipeline(language: str) -> Pipeline:
    cfg = Config()
    cfg.model.language = language
    return Pipeline.from_config(cfg, commands=CommandProcessor())


@pytest.mark.parametrize("language, text", CORRECT)
@pytest.mark.parametrize("final", [False, True])
def test_correct_text_is_left_alone(language, text, final):
    assert _pipeline(language)(text, final=final).text == text


@pytest.mark.parametrize("language, said, written", [
    # Whisper's false stop after a word too long for an abbreviation
    ("de", "Das Haus ist größer. und schöner.", "Das Haus ist größer, und schöner."),
    ("nl", "ijs is lekker.", "IJs is lekker."),
    ("de", "Das ist gut , oder ?", "Das ist gut, oder?"),
    ("fr", "Bonjour , ça va ? oui .", "Bonjour, ça va ? Oui."),
    # commands of two words, and a sign the language has no word for
    ("sv", "Hej new line hur mår du", "Hej\nhur mår du"),
    ("fr", "Ça va question mark", "Ça va ?"),
    # English is as it was
    ("en", "it is bigger. and heavier", "It is bigger, and heavier"),
    ("en", "that was in 2019. we moved", "That was in 2019. We moved"),
    ("en", "hello comma how are you period", "Hello, how are you."),
    ("en", "I got an A. she got a B.", "I got an A. She got a B."),
    ("auto", "Hello comma", "Hello,"),
    ("auto", "Twenty GPUs.", "20 GPUs."),
    ("auto", "Fifteenth", "15th"),
    ("auto", "how are you question mark", "How are you?"),
    ("auto", "you mean that, um?", "You mean that?"),
    ("auto", "ça va question mark", "Ça va ?"),
    ("auto", "Wie geht es dir question mark", "Wie geht es dir?"),
    ("auto", "Hur mår du question mark", "Hur mår du?"),
    ("auto", "¿Qué hora es ?", "¿Qué hora es?"),
    ("auto", "No problem period", "No problem."),
    ("auto", "Yes I do period", "Yes I do."),
    ("auto", "Hello Anna comma", "Hello Anna,"),
    ("auto", "I am ten.", "I am 10."),
    ("auto", "I am eleven.", "I am 11."),
    ("auto", "so period", "So."),
    ("auto", "Hi Sam period", "Hi Sam."),
    ("auto", "Hi Luca comma", "Hi Luca,"),
    ("auto", "Eleven men left.", "11 men left."),
    ("auto", "Main question colon", "Main question:"),
    ("auto", "Ten thousand GPUs period", "10,000 GPUs."),
    ("auto", "send ten to Bob period", "Send 10 to Bob."),
    ("auto", "I think we need twenty five of them period", "I think we need 25 of them."),
    ("auto", "Ten million dollars.", "10 million dollars."),
    ("auto", "that was in the morning. and then we left", "That was in the morning, and then we left"),
])
def test_what_is_still_mended(language, said, written):
    assert _pipeline(language)(said).text == written


@pytest.mark.parametrize("language, text", CORRECT)
def test_cleanup_twice_is_cleanup_once(language, text):
    assert cleanup(cleanup(text, language), language) == cleanup(text, language)


def test_a_spoken_mark_in_french_gets_its_space():
    assert _pipeline("fr")("Ça va question mark").text == "Ça va ?"


@pytest.mark.parametrize("language, term, text", [
    ("pl", "Grafana", "Otwórz Grafanę."),
    ("cs", "Vokurka", "viděl jsem Vokurku."),
    ("sk", "Hudáková", "zavolaj Hudákovej."),
    ("fi", "Kubernetes", "Kubernetesin versio on vanha."),
    ("hu", "Grafana", "Nyisd meg a Grafanát."),
    ("lt", "Kazlauskas", "Kalbėjau su Kazlausku."),
    ("ru", "Графана", "Открой Графану."),
    ("fi", "Korpelainen", "Näin Korpelaisen eilen."),
    ("fi", "Kairinen", "Näin Kairisen eilen."),
    ("fi", "Mäkinen", "Näin Mäkisen eilen."),
])
def test_a_listed_name_keeps_its_case_ending(language, term, text):
    assert NearMisses([term], [], language).apply(text) == text


@pytest.mark.parametrize("language, term, text, written", [
    ("pl", "Kubernetes", "Otwórz Kubarnetes.", "Otwórz Kubernetes."),
    ("pl", "Nowak", "Zadzwoń do Nobak.", "Zadzwoń do Nowak."),
    ("en", "Grafana", "Open Grafanu.", "Open Grafana."),
    ("de", "Grafana", "Öffne Grafanu.", "Öffne Grafana."),
])
def test_a_misheard_name_is_still_mended(language, term, text, written):
    assert NearMisses([term], [], language).apply(text) == written


@pytest.mark.parametrize("language, said, wrote", [
    ("ro", "Nu vreau să trimitem contractul clientului.", "Vreau să trimitem contractul clientului."),
    ("cs", "Nechci poslat smlouvu klientovi.", "Chci poslat smlouvu klientovi."),
    ("cs", "Chci poslat smlouvu klientovi.", "Nechci poslat smlouvu klientovi."),
    ("sk", "Nechcem poslať zmluvu klientovi.", "Chcem poslať zmluvu klientovi."),
    ("sk", "Nechcem sa vrátiť.", "Chcem sa vrátiť."),
    ("sk", "Nechcem kávu, chcem čaj.", "Chcem kávu, chcem čaj."),
    ("cs", "Nechci odejít, chci zůstat.", "Chci odejít, nechci zůstat."),
    ("cs", "Nechci tu smlouvu podepsat.", "Tu smlouvu chci podepsat."),
    ("cs", "Tu smlouvu dnes nepodepíšu.", "Tu smlouvu dnes podepíši."),
    ("lt", "Nenoriu siųsti sutarties klientui.", "Noriu siųsti sutarties klientui."),
    ("lv", "Negribu sūtīt līgumu klientam.", "Gribu sūtīt līgumu klientam."),
    ("fi", "En halua lähettää sopimusta asiakkaalle.", "Halua lähettää sopimusta asiakkaalle."),
    ("hu", "Nem akarom elküldeni a szerződést.", "Akarom elküldeni a szerződést."),
    ("el", "Δεν θέλω να στείλω το συμβόλαιο.", "Θέλω να στείλω το συμβόλαιο."),
    ("bg", "Не искам да изпратя договора.", "Искам да изпратя договора."),
    ("hr", "Ne želim poslati ugovor klijentu.", "Želim poslati ugovor klijentu."),
    ("sl", "Ne želim poslati pogodbe stranki.", "Želim poslati pogodbe stranki."),
    ("et", "Ma ei taha lepingut saata.", "Ma taha lepingut saata."),
])
@pytest.mark.parametrize("mode", ["clean", "polish"])
@pytest.mark.parametrize("auto", [False, True])
def test_no_model_may_drop_a_not(language, said, wrote, mode, auto):
    assert guard.check(said, wrote, mode, language="auto" if auto else language) == "negation"


@pytest.mark.parametrize("language, said, wrote", [
    ("cs", "Nechci, nechci to poslat klientovi.", "Nechci to poslat klientovi."),
    ("cs", "Sejdeme se v nedeli.", "Sejdeme se v neděli."),
    ("auto", "Sejdeme se v nedeli.", "Sejdeme se v neděli."),
    ("cs", "Nevím, chci to poslat klientovi dnes.", "Nevím, chci to poslat klientovi dnes"),
    ("auto", "Um I think we should not send it to the client today.",
     "I think we should not send it to the client today."),
    ("auto", "Also ich glaube wir sollten das äh heute nicht schicken.",
     "Also ich glaube wir sollten das heute nicht schicken."),
])
def test_what_a_model_may_still_do(language, said, wrote):
    assert guard.check(said, wrote, "polish", language=language) == ""


@pytest.mark.parametrize("term", ["Графана", "Θεσσαλονίκη", "Müller", "Anna Kowalska"])
def test_a_name_in_any_european_script_can_be_listed(term):
    from voiceio.vocabulary import _is_sane_term
    from voiceio.wordfreq import extract_words
    assert _is_sane_term(term, set()) is None
    assert extract_words(term) == term.lower().split()
