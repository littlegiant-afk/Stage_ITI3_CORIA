# core/logger.py

class Log:
    # Codes de formatage ANSI (parfaitement supportés sous Linux)
    MAGENTA = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    RESET = '\033[0m'
    BOLD = '\033[1m'

    @classmethod
    def step(cls, msg):
        """Pour annoncer une grande étape (ex: début de calibration)."""
        print(f"\n{cls.MAGENTA}{cls.BOLD}===== {msg.upper()} ====={cls.RESET}\n")

    @classmethod
    def info(cls, msg):
        """Pour une information standard."""
        print(f"{cls.CYAN}[i]{cls.RESET} {msg}")

    @classmethod
    def success(cls, msg):
        """Pour valider la réussite d'une action."""
        print(f"{cls.GREEN}[✓]{cls.RESET} {msg}")

    @classmethod
    def warning(cls, msg):
        """Pour un avertissement (ex: alignement moyen)."""
        print(f"{cls.YELLOW}[!]{cls.RESET} {msg}")

    @classmethod
    def error(cls, msg):
        """Pour une erreur ou un échec."""
        print(f"{cls.RED}[x]{cls.RESET} {msg}")

    @classmethod
    def ask(cls, msg):
        """Pour demander un input à l'utilisateur de manière harmonieuse."""
        # On ajoute un espace à la fin pour que le curseur soit bien placé
        return input(f"{cls.BLUE}[?]{cls.RESET} {msg} ")
