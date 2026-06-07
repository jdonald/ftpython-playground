/*
 * histogram_atomic.c — thread-safe histogram using C11 _Atomic counters.
 *
 * Designed for free-threaded (NoGIL) Python 3.13+.  Multiple Python threads
 * can call count() simultaneously; each bin is an independent atomic int64_t
 * so there are no locks and no data races.
 *
 * The module declares Py_MOD_GIL_NOT_USED (3.13+) so Python will not
 * re-enable the GIL when this extension is imported under a free-threaded build.
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* ------------------------------------------------------------------ */
/* AtomicHistogram object                                              */
/* ------------------------------------------------------------------ */

typedef struct {
    PyObject_HEAD
    Py_ssize_t       num_bins;
    _Atomic int64_t *bins;   /* one cache line per bin is overkill here;
                                false-sharing is acceptable for this demo */
} AtomicHistogram;

static void
AtomicHistogram_dealloc(AtomicHistogram *self)
{
    free(self->bins);
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static PyObject *
AtomicHistogram_new(PyTypeObject *type, PyObject *args, PyObject *kwds)
{
    Py_ssize_t num_bins = 256;
    static char *kwlist[] = {"num_bins", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "|n", kwlist, &num_bins))
        return NULL;
    if (num_bins <= 0) {
        PyErr_SetString(PyExc_ValueError, "num_bins must be positive");
        return NULL;
    }

    AtomicHistogram *self = (AtomicHistogram *)type->tp_alloc(type, 0);
    if (!self)
        return NULL;

    self->num_bins = num_bins;
    self->bins = calloc(num_bins, sizeof(_Atomic int64_t));
    if (!self->bins) {
        Py_DECREF(self);
        return PyErr_NoMemory();
    }
    return (PyObject *)self;
}

/*
 * count(values, lo=0, hi=None)
 *
 * Accepts a list/tuple of ints (or any iterable of ints) and increments the
 * appropriate bin for each value.  lo and hi define the value range mapped to
 * [0, num_bins).  Values outside [lo, hi) are silently skipped.
 *
 * This function deliberately holds the GIL while iterating Python objects
 * (required for correctness), but the atomic increments are done without any
 * additional locking, so multiple threads calling count() on the *same*
 * AtomicHistogram instance are data-race-free.
 */
static PyObject *
AtomicHistogram_count(AtomicHistogram *self, PyObject *args, PyObject *kwds)
{
    PyObject *values_obj;
    long long lo = 0;
    PyObject *hi_obj = Py_None;
    static char *kwlist[] = {"values", "lo", "hi", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "O|LO", kwlist,
                                     &values_obj, &lo, &hi_obj))
        return NULL;

    long long hi;
    if (hi_obj == Py_None) {
        hi = lo + (long long)self->num_bins;
    } else {
        hi = PyLong_AsLongLong(hi_obj);
        if (hi == -1 && PyErr_Occurred())
            return NULL;
    }

    double scale = (double)self->num_bins / (double)(hi - lo);

    PyObject *iter = PyObject_GetIter(values_obj);
    if (!iter)
        return NULL;

    PyObject *item;
    while ((item = PyIter_Next(iter)) != NULL) {
        long long v = PyLong_AsLongLong(item);
        Py_DECREF(item);
        if (v == -1 && PyErr_Occurred()) {
            Py_DECREF(iter);
            return NULL;
        }
        if (v >= lo && v < hi) {
            Py_ssize_t bin = (Py_ssize_t)((v - lo) * scale);
            if (bin >= self->num_bins)
                bin = self->num_bins - 1;
            /* atomic fetch-and-add: safe across concurrent threads */
            atomic_fetch_add_explicit(&self->bins[bin], 1,
                                      memory_order_relaxed);
        }
    }
    Py_DECREF(iter);
    if (PyErr_Occurred())
        return NULL;
    Py_RETURN_NONE;
}

/* count_array(data: array.array | bytes | bytearray, lo, hi)
 *
 * Fast path: accepts a buffer (e.g. array.array of 'q' / int64) and counts
 * without going through Python iteration.  Releases the GIL during the tight
 * loop so that multiple threads can run truly in parallel on free-threaded
 * builds *and* on GIL builds (via Py_BEGIN_ALLOW_THREADS).
 */
static PyObject *
AtomicHistogram_count_buffer(AtomicHistogram *self, PyObject *args, PyObject *kwds)
{
    Py_buffer view;
    long long lo = 0, hi_val = 0;
    static char *kwlist[] = {"data", "lo", "hi", NULL};

    if (!PyArg_ParseTupleAndKeywords(args, kwds, "y*LL", kwlist,
                                     &view, &lo, &hi_val))
        return NULL;

    /* We only handle byte buffers here for simplicity; caller packs int64s */
    Py_ssize_t n_bytes = view.len;
    const char *buf = (const char *)view.buf;

    if (n_bytes % sizeof(int64_t) != 0) {
        PyBuffer_Release(&view);
        PyErr_SetString(PyExc_ValueError, "buffer length not a multiple of 8");
        return NULL;
    }
    Py_ssize_t n = n_bytes / sizeof(int64_t);
    Py_ssize_t num_bins = self->num_bins;
    double scale = (double)num_bins / (double)(hi_val - lo);
    _Atomic int64_t *bins = self->bins;

    /* Release the GIL: the tight loop accesses only C memory */
    Py_BEGIN_ALLOW_THREADS
    const int64_t *data = (const int64_t *)buf;
    for (Py_ssize_t i = 0; i < n; i++) {
        int64_t v = data[i];
        if (v >= lo && v < hi_val) {
            Py_ssize_t bin = (Py_ssize_t)((v - lo) * scale);
            if (bin >= num_bins)
                bin = num_bins - 1;
            atomic_fetch_add_explicit(&bins[bin], 1, memory_order_relaxed);
        }
    }
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&view);
    Py_RETURN_NONE;
}

static PyObject *
AtomicHistogram_reset(AtomicHistogram *self, PyObject *Py_UNUSED(ignored))
{
    for (Py_ssize_t i = 0; i < self->num_bins; i++)
        atomic_store_explicit(&self->bins[i], 0, memory_order_relaxed);
    Py_RETURN_NONE;
}

static PyObject *
AtomicHistogram_get_counts(AtomicHistogram *self, PyObject *Py_UNUSED(ignored))
{
    PyObject *list = PyList_New(self->num_bins);
    if (!list)
        return NULL;
    for (Py_ssize_t i = 0; i < self->num_bins; i++) {
        int64_t v = atomic_load_explicit(&self->bins[i], memory_order_relaxed);
        PyObject *item = PyLong_FromLongLong(v);
        if (!item) {
            Py_DECREF(list);
            return NULL;
        }
        PyList_SET_ITEM(list, i, item);
    }
    return list;
}

static PyObject *
AtomicHistogram_total(AtomicHistogram *self, PyObject *Py_UNUSED(ignored))
{
    int64_t total = 0;
    for (Py_ssize_t i = 0; i < self->num_bins; i++)
        total += atomic_load_explicit(&self->bins[i], memory_order_relaxed);
    return PyLong_FromLongLong(total);
}

static PyObject *
AtomicHistogram_repr(AtomicHistogram *self)
{
    return PyUnicode_FromFormat("AtomicHistogram(num_bins=%zd)", self->num_bins);
}

static PyMethodDef AtomicHistogram_methods[] = {
    {"count",        (PyCFunction)AtomicHistogram_count,
     METH_VARARGS | METH_KEYWORDS,
     "count(values, lo=0, hi=None) — iterate values and increment bins"},
    {"count_buffer", (PyCFunction)AtomicHistogram_count_buffer,
     METH_VARARGS | METH_KEYWORDS,
     "count_buffer(data: bytes, lo, hi) — fast path for packed int64 buffers (GIL released)"},
    {"reset",        (PyCFunction)AtomicHistogram_reset,
     METH_NOARGS, "reset all bins to zero"},
    {"get_counts",   (PyCFunction)AtomicHistogram_get_counts,
     METH_NOARGS, "return list of bin counts"},
    {"total",        (PyCFunction)AtomicHistogram_total,
     METH_NOARGS, "return total count across all bins"},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject AtomicHistogramType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name      = "histogram_atomic.AtomicHistogram",
    .tp_basicsize = sizeof(AtomicHistogram),
    .tp_dealloc   = (destructor)AtomicHistogram_dealloc,
    .tp_repr      = (reprfunc)AtomicHistogram_repr,
    .tp_flags     = Py_TPFLAGS_DEFAULT,
    .tp_new       = AtomicHistogram_new,
    .tp_methods   = AtomicHistogram_methods,
};

/* ------------------------------------------------------------------ */
/* Module-level helpers                                                */
/* ------------------------------------------------------------------ */

/*
 * parallel_sum(values: list[int]) — sum a list of ints, releasing the GIL
 * during the C loop.  Demonstrates GIL release from a C extension.
 */
static PyObject *
parallel_sum(PyObject *Py_UNUSED(module), PyObject *arg)
{
    if (!PyList_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "expected a list");
        return NULL;
    }
    Py_ssize_t n = PyList_GET_SIZE(arg);

    /* Copy values to a C array while holding the GIL */
    int64_t *arr = malloc(n * sizeof(int64_t));
    if (!arr)
        return PyErr_NoMemory();

    for (Py_ssize_t i = 0; i < n; i++) {
        PyObject *item = PyList_GET_ITEM(arg, i);
        arr[i] = PyLong_AsLongLong(item);
        if (arr[i] == -1 && PyErr_Occurred()) {
            free(arr);
            return NULL;
        }
    }

    int64_t total = 0;
    Py_BEGIN_ALLOW_THREADS
    for (Py_ssize_t i = 0; i < n; i++)
        total += arr[i];
    Py_END_ALLOW_THREADS

    free(arr);
    return PyLong_FromLongLong(total);
}

static PyMethodDef module_methods[] = {
    {"parallel_sum", parallel_sum, METH_O,
     "parallel_sum(values) — sum list of ints, releasing the GIL"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef moduledef = {
    PyModuleDef_HEAD_INIT,
    .m_name    = "histogram_atomic",
    .m_doc     = "Atomic histogram C extension for free-threaded Python benchmarks",
    .m_size    = -1,
    .m_methods = module_methods,
};

PyMODINIT_FUNC
PyInit_histogram_atomic(void)
{
    if (PyType_Ready(&AtomicHistogramType) < 0)
        return NULL;

    PyObject *m = PyModule_Create(&moduledef);
    if (!m)
        return NULL;

#ifdef Py_GIL_DISABLED
    /* Free-threaded build: declare this module safe without the GIL.
     * PyUnstable_Module_SetGIL is only linked in the free-threaded build. */
    if (PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED) < 0) {
        Py_DECREF(m);
        return NULL;
    }
#endif

    Py_INCREF(&AtomicHistogramType);
    if (PyModule_AddObject(m, "AtomicHistogram", (PyObject *)&AtomicHistogramType) < 0) {
        Py_DECREF(&AtomicHistogramType);
        Py_DECREF(m);
        return NULL;
    }

    PyModule_AddIntConstant(m, "HAS_FREE_THREADING",
#ifdef Py_GIL_DISABLED
        1
#else
        0
#endif
    );

    return m;
}
