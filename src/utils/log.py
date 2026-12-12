import os
import sys
import logging
import contextlib
import datetime
import traceback
from typing import Union
from src.utils.variables import DEFAULT_LOG_FOLDER
from src.utils.configs import LogConfigs

# The format of the lines on the console and in the log files.
LOG_FORMAT = '%(asctime)s | %(levelname)9s | %(message)s'


def get_logger(name: str, log_folder: str, mode: str = 'smart', catch_crashes: bool = True):
    """Return a logger. 'smart' writes to the console and to <log_folder>/<name>/<name>.log; 'dumb' only prints.

    With catch_crashes, a smart logger also writes the error that ends the process (an uncaught exception), with its
    traceback, to its file and the console: the defender's and the attacker's loggers do. The loggers of the models
    that a side trains leave it to the side's logger (catch_crashes False), and log their own errors with
    logging_crashes.
    """
    if mode == 'smart':
        log_folder = os.path.join(log_folder, name)
        my_logger = SmartLogger(name, verbose=False, log_dir=log_folder)

        if catch_crashes:
            def handle_exception(exc_type, exc_value, exc_traceback):
                """Log an uncaught exception, with its traceback, to the log file and the console."""
                my_logger.exception("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))

            sys.excepthook = handle_exception

        return my_logger
    elif mode == 'dumb':
        return DumbLogger(name)
    else:
        raise ValueError('Mode "{}" not supported!'.format(mode))


def get_logger_from_configs(configs: LogConfigs):
    """Return the logger that the configs describe."""
    return get_logger(name=configs.name,
                    log_folder=configs.log_folder,
                    mode=configs.log_mode)


def print_to_stderr(msg, *args, **kwargs):
    """Print a message to stderr, with the traceback that a logging call's exc_info names. The other options of the
    logging calls (stack_info, stacklevel, extra) do not apply to a print and are dropped."""
    exc_info = kwargs.pop('exc_info', None)
    for name in ('stack_info', 'stacklevel', 'extra'):
        kwargs.pop(name, None)
    print(msg, *args, file=sys.stderr, **kwargs)
    if exc_info:
        if isinstance(exc_info, BaseException):
            exc_info = (type(exc_info), exc_info, exc_info.__traceback__)
        elif not isinstance(exc_info, tuple):
            exc_info = sys.exc_info()
        traceback.print_exception(*exc_info, file=sys.stderr)


@contextlib.contextmanager
def logging_crashes(model_logger, side_logger):
    """Write an error that ends the block, with its traceback, into the log of the model being trained, and name the
    model and its log in the side's log. The error then goes on, and the side's logger writes it when it ends the
    process (get_logger)."""
    try:
        yield
    except BaseException as error:
        model_logger.error_to_file(f'Stopped by {type(error).__name__}: {error}', exc_info=True)
        log_file = model_logger.get_log_file() if model_logger.get_mode() == 'smart' else None
        where = f'; its log: {log_file}' if log_file else ''
        side_logger.print_it(f'{model_logger.name} stopped by {type(error).__name__}{where}')
        raise


class LabelFormatter(logging.Formatter):
    """LOG_FORMAT, with a logger's label, 'MIA <name>', in place of the level name on its INFO lines."""
    def __init__(self, label: str):
        """Keep the label of the logger's INFO lines."""
        super().__init__(LOG_FORMAT)
        self.label = label

    def format(self, record: logging.LogRecord) -> str:
        """Format the record; an INFO record is formatted as a copy with the label as its level name, so that the
        record itself stays unchanged."""
        if record.levelno == logging.INFO:
            record = logging.makeLogRecord({**record.__dict__, 'levelname': self.label})
        return super().format(record)


class DumbLogger:
    """A logger that only prints to the console, with the methods of SmartLogger."""
    def __init__(self, name: str):
        """Keep the logger's name."""
        self.name = name

    @staticmethod
    def print_it(msg, *args, console_only=False, file_only=False, **kwargs):
        """Logging method for the MIA level. The `msg` gets logged both to stdout and to file
        (if a file handler is present), irrespective of verbosity settings.
        If console_only=True, prints only to console, never to log file.
        If file_only=True, logs only to file, never to console."""
        if console_only and file_only:
            raise ValueError("Cannot set both console_only and file_only")
        if console_only:
            return print(msg, *args, **kwargs)
        else:
            # For DumbLogger, file_only doesn't make sense since there's no file logging
            return print(msg, *args, **kwargs)

    @staticmethod
    def print_it_same_line(msg, *args, console_only=False, file_only=False, **kwargs):
        """Logging method for the MIA level. The `msg` gets logged both to stdout and to file
        (if a file handler is present), irrespective of verbosity settings.
        If console_only=True, prints only to console on same line, never to log file.
        If file_only=True, logs only to file on same line, never to console."""
        if console_only and file_only:
            raise ValueError("Cannot set both console_only and file_only")
        if console_only:
            return print(msg, end='\r', *args, **kwargs)
        else:
            # For DumbLogger, file_only doesn't make sense since there's no file logging
            return print(msg, end='\r', *args, **kwargs)

    def set_logger_newline(self, console_only: bool = False):
        """End the line that print_it_same_line left open."""
        print()

    @staticmethod
    def print_error_to_console(msg, *args, **kwargs):
        """Print error messages to stderr."""
        return print_to_stderr(msg, *args, **kwargs)

    @staticmethod
    def error(msg, *args, **kwargs):
        """Print error messages to stderr (console only for DumbLogger)."""
        return print_to_stderr(msg, *args, **kwargs)

    @staticmethod
    def critical(msg, *args, **kwargs):
        """Print critical error messages to stderr (console only for DumbLogger)."""
        return print_to_stderr(msg, *args, **kwargs)
    
    def get_folder(self):
        """Return None: the logger writes no file."""
        return None

    def error_to_file(self, msg, *args, **kwargs):
        """Do nothing: the logger writes no file."""
    
    def get_mode(self):
        """Return 'dumb'."""
        return 'dumb'

class SmartLogger(logging.getLoggerClass()):
    """A logger that writes each message, with its time, to the console and to its log file."""
    def __init__(self, name, verbose, log_dir='logs'):
        """Create a custom logger with the specified `name`. When `log_dir` is None, a simple
        console logger is created. Otherwise, a file logger is created in addition to the console
        logger.

        This custom logger class adds an extra logging level FRAMEWORK (at INFO priority), with the
        aim of logging messages irrespective of any verbosity settings.

        By default, the five standard logging levels (DEBUG through CRITICAL) only display
        information in the log file if a file handler is added to the logger, but **not** to the
        console.

        :param name: name for the logger
        :param verbose: bool: whether the logging should be verbose; if True, then all messages get
            logged both to stdout and to the log file (if `log_dir` is specified); if False, then
            messages only get logged to the log file (if `log_dir` is specified), with the exception
            of FRAMEWORK level messages which get logged either way
        :param log_dir: str: (optional) the directory for the log file; if not present, no log file
            is created
        """
        # Create custom logger logging all five levels
        super().__init__(name)
        self.setLevel(logging.DEBUG)

        # The label of this logger's INFO lines. Its formatters write it: a level name set with logging.addLevelName
        # would hold for every logger, and label their lines with the name of the last logger made.
        self.label = 'MIA {}'.format(name)

        # Determine verbosity settings
        self.verbose = verbose

        # Create stream handler for logging to stdout (log all five levels)
        self.stdout_handler = logging.StreamHandler(sys.stdout)
        self.stdout_handler.setLevel(logging.INFO)
        self.stdout_handler.setFormatter(LabelFormatter(self.label))
        self.enable_console_output()

        self.file_handler = None
        if log_dir:
            self.log_dir = log_dir
            self.add_file_handler()

        self.name = name
    
    def get_name(self):
        """Return the logger's name."""
        return self.name
    
    def get_folder(self):
        """Return the folder of the log file."""
        return self.log_dir
    
    def get_mode(self):
        """Return 'smart'."""
        return 'smart'
    
    def get_verbosity(self):
        """Return whether the standard levels reach the console as well as the file."""
        return self.verbose

    def add_file_handler(self):
        """Add a file handler for this logger with the specified `name` (and store the log file
        under `log_dir`)."""
        # Format for file log
        formatter = LabelFormatter(self.label)

        if not os.path.exists(self.log_dir):
            try:
                os.makedirs(self.log_dir)
            except:
                print(f"{self.__class__.__name__}: Cannot create directory {self.log_dir}. ",
                        end='', file=sys.stderr)
                self.log_dir = '/tmp' if sys.platform.startswith('linux') else '.'
                print(f"Defaulting to {self.log_dir}.", file=sys.stderr)
        log_file = self.get_log_file()

        # Create file handler for logging to a file (log all five levels)
        self.file_handler = logging.FileHandler(log_file)
        self.file_handler.setLevel(logging.DEBUG)
        self.file_handler.setFormatter(formatter)
        self.addHandler(self.file_handler)

    def get_log_dir(self):
        """Return the folder of the log file."""
        return self.log_dir
    
    def get_log_file(self):
        """Return the path of the log file: <folder>/<name>.log."""
        return "{}/{}.log".format(self.log_dir, self.name)

    def has_console_handler(self):
        """Return whether the logger writes to the console."""
        return len([h for h in self.handlers if type(h) == logging.StreamHandler]) > 0

    def has_file_handler(self):
        """Return whether the logger writes to its log file. A file added with add_extra_file does not count."""
        return self.file_handler is not None and self.file_handler in self.handlers

    def add_extra_file(self, path: str, mode: str = 'a') -> logging.FileHandler:
        """Write every line to the file at path as well, from now until remove_extra_file: after its lines (mode
        'a') or in place of them (mode 'w'). Return the file's handler."""
        handler = logging.FileHandler(path, mode=mode)
        handler.setLevel(logging.DEBUG)
        handler.setFormatter(LabelFormatter(self.label))
        self.addHandler(handler)
        return handler

    def remove_extra_file(self, handler: logging.FileHandler):
        """Stop writing to a file that add_extra_file added, and close it."""
        self.removeHandler(handler)
        handler.close()

    def error_to_file(self, msg, *args, **kwargs):
        """Log an error to the log file only, e.g. with its traceback (exc_info=True), when the console shows it
        elsewhere."""
        had_console = self.has_console_handler()
        self.disable_console_output()
        try:
            super().error(msg, *args, **kwargs)
        finally:
            if had_console:
                self.enable_console_output()

    def disable_console_output(self):
        """Stop writing to the console."""
        if not self.has_console_handler():
            return
        self.removeHandler(self.stdout_handler)

    def enable_console_output(self):
        """Write to the console again."""
        if self.has_console_handler():
            return
        self.addHandler(self.stdout_handler)

    def disable_file_output(self):
        """Stop writing to the log file."""
        if not self.has_file_handler():
            return
        self.removeHandler(self.file_handler)

    def enable_file_output(self):
        """Write to the log file again."""
        if self.has_file_handler():
            return
        self.addHandler(self.file_handler)

    def set_logger_inline(self):
        """Make each console message overwrite the last one, as for a progress count."""
        self.stdout_handler.terminator = '\r'

    def set_logger_newline(self, console_only: bool = False):
        """End the overwritten line, and write one message per line again."""
        self.print_it('', console_only=console_only)
        self.stdout_handler.terminator = '\n'

    def print_it_log_file_only(self, msg, *args, **kwargs):
        """Log only to file, never to console. Deprecated: use print_it(file_only=True) instead."""
        previous_verbosity = self.verbose
        self.verbose = False
        self._custom_log(super().info, msg, *args, **kwargs)
        self.verbose = previous_verbosity

    def print_it(self, msg, *args, console_only=False, file_only=False, **kwargs):
        """Logging method for the MIA level. The `msg` gets logged both to stdout and to file
        (if a file handler is present), irrespective of verbosity settings.
        If console_only=True, prints only to console, never to log file.
        If file_only=True, logs only to file, never to console."""
        if console_only and file_only:
            raise ValueError("Cannot set both console_only and file_only")
        elif console_only:
            # Temporarily disable file output if it exists
            had_file = self.has_file_handler()
            if had_file:
                self.disable_file_output()
            # Print to console only, format the message like a normal INFO log message but print only to console
            timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
            level_name = self.label
            formatted_msg = f'{timestamp} | {level_name:9s} | {msg}'
            print(formatted_msg, *args, **kwargs)
            # Re-enable file output
            if had_file:
                self.enable_file_output()
        elif file_only:
            # Temporarily set verbose to False to ensure file-only logging
            previous_verbosity = self.verbose
            self.verbose = False
            result = self._custom_log(super().info, msg, *args, **kwargs)
            self.verbose = previous_verbosity
            return result
        else:
            return super().info(msg, *args, **kwargs)

    def print_it_same_line(self, msg, *args, console_only=False, file_only=False, **kwargs):
        """Logging method for the MIA level. The `msg` gets logged both to stdout and to file
        (if a file handler is present), irrespective of verbosity settings.
        If console_only=True, prints only to console on same line, never to log file.
        If file_only=True, logs only to file, never to console."""
        if console_only and file_only:
            raise ValueError("Cannot set both console_only and file_only")
        elif console_only:
            # Temporarily disable file output if it exists
            had_file = self.has_file_handler()
            if had_file:
                self.disable_file_output()
            # Print to console only
            timestamp = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S,%f')[:-3]
            level_name = self.label
            formatted_msg = f'{timestamp} | {level_name:9s} | {msg}'
            print(formatted_msg, end='\r', *args, **kwargs)
            # Re-enable file output
            if had_file:
                self.enable_file_output()
        elif file_only:
            # Temporarily set verbose to False to ensure file-only logging
            previous_verbosity = self.verbose
            self.verbose = False
            result = self._custom_log(super().info, msg, *args, **kwargs)
            self.verbose = previous_verbosity
            return result
        else:
            # For file logging, we need to log normally since same line doesn't make sense in files
            return super().info(msg, *args, **kwargs)

    def print_error_to_console(self, msg, *args, **kwargs):
        """Print error messages to stderr (console) and also to log file.
        Note: This method is equivalent to logger.error() for SmartLogger."""
        # Print to stderr for immediate visibility
        print_to_stderr(msg, *args, **kwargs)
        # Also log to file using standard logging mechanism
        if self.has_file_handler():
            # Temporarily set console handler level to prevent duplicate output
            if self.has_console_handler():
                old_level = self.stdout_handler.level
                self.stdout_handler.setLevel(logging.CRITICAL + 1)
            # Call parent's error method which will log to file
            super().error(msg, *args, **kwargs)
            # Restore console handler level
            if self.has_console_handler():
                self.stdout_handler.setLevel(old_level)

    def _custom_log(self, func, msg, *args, **kwargs):
        """Helper method for logging DEBUG through CRITICAL messages by calling the appropriate
        `func()` from the base class."""
        # Log normally if verbosity is on
        if self.verbose:
            return func(msg, *args, **kwargs)

        # If verbosity is off and there is no file handler, there is nothing left to do
        if not self.has_file_handler():
            return

        # If verbosity is off and a file handler is present, then disable stdout logging, log, and
        # finally reenable stdout logging
        self.disable_console_output()
        func(msg, *args, **kwargs)
        self.enable_console_output()

    def debug(self, msg, *args, **kwargs):
        """Log at the DEBUG level: to the file, and to the console when verbose."""
        self._custom_log(super().debug, msg, *args, **kwargs)

    def info(self, msg, *args, **kwargs):
        """Log at the INFO level: to the file, and to the console when verbose."""
        self._custom_log(super().info, msg, *args, **kwargs)

    def warning(self, msg, *args, **kwargs):
        """Log at the WARNING level: to the file, and to the console when verbose."""
        self._custom_log(super().warning, msg, *args, **kwargs)

    def error(self, msg, *args, **kwargs):
        """Print error messages to stderr (console) and also log to file."""
        # Log to file using standard logging mechanism
        if self.has_file_handler():
            # Temporarily set console handler level to prevent duplicate output
            if self.has_console_handler():
                old_level = self.stdout_handler.level
                self.stdout_handler.setLevel(logging.CRITICAL + 1)
            # Call parent's error method which will log to file
            super().error(msg, *args, **kwargs)
            # Restore console handler level
            if self.has_console_handler():
                self.stdout_handler.setLevel(old_level)
        # Also print to stderr for immediate visibility
        print_to_stderr(msg, *args, **kwargs)

    def critical(self, msg, *args, **kwargs):
        """Print critical error messages to stderr (console) and also log to file."""
        # Log to file using standard logging mechanism
        if self.has_file_handler():
            # Temporarily set console handler level to prevent duplicate output
            if self.has_console_handler():
                old_level = self.stdout_handler.level
                self.stdout_handler.setLevel(logging.CRITICAL + 1)
            # Call parent's critical method which will log to file
            super().critical(msg, *args, **kwargs)
            # Restore console handler level
            if self.has_console_handler():
                self.stdout_handler.setLevel(old_level)
        # Also print to stderr for immediate visibility
        print_to_stderr(msg, *args, **kwargs)


MyLogger = Union[SmartLogger, DumbLogger]

class Loggable():
    """A class that logs through self.logger; without a logger given, it only prints."""
    def __init__(self, logger: MyLogger = None):
        """Keep the logger, or make one that only prints."""
        if logger is None:
            self.logger = get_logger(name='log', log_folder=DEFAULT_LOG_FOLDER, mode='dumb')
        else:
            self.logger = logger

    def reset_logger(self):
        """Replace the logger with a new one of the same kind, name and folder."""
        if self.logger.get_mode() == 'dumb':
            self.logger = get_logger(name='log', log_folder=DEFAULT_LOG_FOLDER, mode='dumb')
        elif self.logger.get_mode() == 'smart':
            self.logger = SmartLogger(name=self.logger.get_name(),
                                    verbose=self.logger.get_verbosity(),
                                    log_dir=self.logger.get_log_dir())
    
