import builtins
from IPython.display import display, Markdown
from functools import wraps
from typing import Optional, Callable
import numpy as np
import inspect


class Binder:
    def __init__(self):
        self.g = None

    def bind(self, global_vars):
        self.g = global_vars
        print("✅ well done! You are ready to get started")

    def captured(self, varname: str):
        if varname in Captured(self.g):
            return Captured(self.g)[varname]
        return None


class Captured:
    def __init__(self, g):
        self.g = g

    def __getitem__(self, key):
        return self.g[key]

    def __contains__(self, key):
        return key in self.g

    def keys(self):
        return self.g.keys()

    def lookup(self, keys):
        return [self.g[k] for k in keys]


binder = Binder()


def exercise_checker(
    hint: Optional[str] = None,
    check_NAs: bool = True,
    success_img: str = None,
    success_msg: str = None,
):
    """
    simple decorator to check for invalid/empty/not defined values in specific global-scoped variables.

    usage: decorate a function that will need access to global variables, the values of the global variables will be retrieved, inspected and will have basic checks (should not be `None`, should not be `...`, etc..)
    If the basic checks fail, a warning message is printed.
    If the basic checks pass, the decorated function is called, with the requested globals. this means that the names of the parameters of the decorated function must match the names of the global variables, creating coupling between the notebook and the checking function. This creates an incentive to have meaningful human-readable names in the notebook.

    If the decorated function returns something, that is rendered as-is in markdown format. If assertions fail, assertion message is printed. If other errors occur, the full stack trace is shown, to make it easier to debug.

    Args:
        hint = None: a hint to show the learner, if they so request it
        check_NAs = True: should the wraper check for NAs and show standard messages? In most cases, yes. but when the exercise is about creating a variable into scope/importing a library into scope, etc.. it can be disabled to have more fine tuned control of the error message
    """
    invalid_values = {
        None: "is not defined!",
        Ellipsis: "does not have a value!",
        # pd.NA: "is NA!",
        np.nan: "is NaN!",
    }

    def is_invalid(value):
        for invalid_value in invalid_values:
            if value is invalid_value:
                return True
        return False

    def decorator(inner: Callable):
        @wraps(inner)
        def wrapper(*args, **kwargs):
            if len(args) == 1 and str(args[0]).lower() == "hint":
                if hint:
                    return Markdown("ℹ️ - " + hint)
                else:
                    return Markdown("🤷 - No hint for this one. Sorry!")

            param_names = inner.__code__.co_varnames[: inner.__code__.co_argcount]
            captured_globals = [binder.captured(name) for name in param_names]

            if check_NAs:
                issues = []
                for name, value in zip(param_names, captured_globals):
                    if is_invalid(value):
                        issues.append(f"- *`{name}`* {invalid_values[value]}")

                if issues:
                    return Markdown("### ⚠️ Something seems off\n" + "\n".join(issues))

            try:
                result = inner(*captured_globals, **kwargs)
                if result is None:
                    result = "### ✅ Looks good!"
                if success_img:
                    result += "<br/>" * 2 + f"![wohoooo! well done!]({success_img})"
                if success_msg:
                    result += "<br/>" * 2 + """\n# Congratulations!\n""" + success_msg
                return Markdown(result)
            except AssertionError as e:
                display(Markdown("### ⛔ AssertionError: " + str(e)))
                raise AssertionError(e) from None

            return result

        return wrapper

    return decorator

