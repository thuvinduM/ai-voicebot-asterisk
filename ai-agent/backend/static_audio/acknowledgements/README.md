# Acknowledgement audio (pre-generated, local, zero runtime cost)

Drop pre-recorded clips here to be used instead of the one-time startup
synthesis fallback. Naming (extension can be .wav or .mp3):

    si/default.wav
    si/home_loan.wav
    si/personal_loan.wav
    si/credit_card.wav
    si/account.wav
    si/balance.wav
    si/transaction.wav
    si/card.wav
    si/loan.wav

    en/default.wav
    en/home_loan.wav
    ...same set...

If a file is missing, main.py's preload_acknowledgements() synthesizes it
ONCE at startup (same pattern as the existing trouble-phrase cache) and
keeps it in memory — never on a per-turn basis.
