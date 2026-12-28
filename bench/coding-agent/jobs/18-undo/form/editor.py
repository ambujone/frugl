class Editor:
    def __init__(self):
        self.values = {}
        self.last = None

    def set(self, name, value):
        self.last = (name, self.values.get(name))
        self.values[name] = value

    def undo(self):
        name, value = self.last
        self.values[name] = value
