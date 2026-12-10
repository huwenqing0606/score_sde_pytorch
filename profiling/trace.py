"""Read the event array of a Chrome trace without loading the whole file."""
import json
import re
from pathlib import Path


_CHUNK_SIZE = 256 * 1024
_WHITESPACE = re.compile(r'[ \t\r\n]*')
_SCALAR_END = re.compile(r'[ \t\r\n,\]}]')


class _JsonStream:
  def __init__(self, file):
    self.file = file
    self.buffer = ''
    self.offset = 0
    self.decoder = json.JSONDecoder()

  def _refill(self):
    chunk = self.file.read(_CHUNK_SIZE)
    if not chunk:
      return False
    self.buffer = self.buffer[self.offset:] + chunk
    self.offset = 0
    return True

  def peek(self):
    while True:
      self.offset = _WHITESPACE.match(self.buffer, self.offset).end()
      if self.offset < len(self.buffer):
        return self.buffer[self.offset]
      if not self._refill():
        return ''

  def expect(self, token):
    if self.peek() != token:
      raise ValueError(f'Expected {token!r} in the Chrome trace')
    self.offset += 1

  def value(self):
    first = self.peek()
    # A numeric value at the end of a chunk may decode as a valid prefix.
    if first and first not in ('{', '[', '"'):
      while _SCALAR_END.search(self.buffer, self.offset) is None and self._refill():
        pass
    while True:
      try:
        value, self.offset = self.decoder.raw_decode(self.buffer, self.offset)
        return value
      except json.JSONDecodeError as error:
        # Only strings can run far past an error position at a chunk boundary.
        # A malformed record in the middle of a file should fail immediately.
        if (error.msg != 'Unterminated string starting at'
            and len(self.buffer) - error.pos > len('-Infinity')):
          raise
        if not self._refill():
          raise

  def array(self):
    self.expect('[')
    if self.peek() != ']':
      while True:
        yield self.value()
        if self.peek() != ',':
          break
        self.offset += 1
    self.expect(']')


def iter_trace_events(path):
  """Yield decoded events from the top-level traceEvents array in file order."""
  with Path(path).open(encoding='utf-8') as file:
    stream = _JsonStream(file)
    stream.expect('{')
    found = False
    if stream.peek() != '}':
      while True:
        name = stream.value()
        if not isinstance(name, str):
          raise ValueError('Expected a property name in the Chrome trace')
        stream.expect(':')
        if name == 'traceEvents':
          if found:
            raise ValueError('Multiple traceEvents arrays in the Chrome trace')
          found = True
          yield from stream.array()
        else:
          stream.value()
        if stream.peek() != ',':
          break
        stream.offset += 1
    stream.expect('}')
    if stream.peek():
      raise ValueError('Unexpected data after the Chrome trace')
    if not found:
      raise ValueError('Missing traceEvents array in the Chrome trace')
