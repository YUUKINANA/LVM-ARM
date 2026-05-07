#ifndef RM_API_GLOBAL_H
#define RM_API_GLOBAL_H

#include <QtCore/qglobal.h>

#if defined(RM_API_LIBRARY)
#  define RM_APISHARED_EXPORT Q_DECL_EXPORT
#else
#  define RM_APISHARED_EXPORT Q_DECL_IMPORT
#endif

#endif // RM_API_GLOBAL_H
