import telegram
import pathlib
import yaml
import os

from .variables import PATH_REPO

class TelBotManager():
    """Sends messages to a Telegram channel, with the bot's token and the channel read from secrets.yml. Unused."""
    def __init__(self, secrets_file = None):
        """Make the bot from the secrets file, secrets.yml at the repository root by default."""
        if secrets_file is None:
            secrets_file = os.path.join(PATH_REPO, "secrets.yml")
        self.get_bot(secrets_file)

    def get_bot(self, secrets_file):
        """Make the bot from the token and the channel in the secrets file."""
        with open(secrets_file, "r") as readfile:
            secrets = yaml.safe_load(readfile)
        self.telegram_bot = telegram.Bot(token=secrets['telegram']['bot'])
        self.telegram_channel = secrets['telegram']['channel']

    async def send_message(self, text):
        """Send a message to the channel."""
        async with self.telegram_bot:
            await self.telegram_bot.send_message(text=text,
                                                chat_id=self.telegram_channel)

    async def run_bot(self, messages):
        """Send the messages to the channel together, one per line."""
        text = '\n'.join(messages)
        await self.send_message(text)

